const cameraWidget = document.querySelector('#cameraWidget');
const cameraVideo = document.querySelector('#cameraVideo');
const cameraButton = document.querySelector('#cameraButton');
const cameraStatus = document.querySelector('#cameraStatus');

const visionVersion = '0.10.21';
const wasmFiles = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${visionVersion}/wasm`;
const faceModel = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const handModel = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

let faceLandmarker;
let handLandmarker;
let visionModule;
let visionFiles;
let cameraStream;
let cameraRunning = false;
let handGestureAvailable = false;
let mouthWasOpen = false;
let handGesture = 'none';
let handGestureCandidate = 'none';
let handGestureCandidateFrames = 0;
let lastBarkAt = 0;
let headPoseSamples = [];
let lastHeadWiggleAt = 0;

const headGestureWindowMs = 900;
const headGestureCooldownMs = 1000;
const handGestureConfirmFrames = 3;

function setCameraStatus(message, state = '') {
  cameraStatus.textContent = message;
  cameraStatus.dataset.state = state;
}

async function loadVision() {
  if (visionModule && visionFiles) return;
  visionModule = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${visionVersion}/+esm`);
  visionFiles = await visionModule.FilesetResolver.forVisionTasks(wasmFiles);
}

async function loadFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;

  setCameraStatus('正在准备嘴型识别…');
  await loadVision();
  const options = {
    baseOptions: { modelAssetPath: faceModel },
    runningMode: 'VIDEO',
    numFaces: 1,
    outputFaceBlendshapes: false,
    minFaceDetectionConfidence: 0.55,
    minFacePresenceConfidence: 0.55,
    minTrackingConfidence: 0.55
  };

  try {
    faceLandmarker = await visionModule.FaceLandmarker.createFromOptions(visionFiles, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: 'GPU' }
    });
  } catch (gpuError) {
    console.warn('GPU face tracking unavailable; retrying on CPU.', gpuError);
    faceLandmarker = await visionModule.FaceLandmarker.createFromOptions(visionFiles, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: 'CPU' }
    });
  }
  return faceLandmarker;
}

async function loadHandLandmarker() {
  if (handLandmarker) return handLandmarker;

  setCameraStatus('正在准备握拳识别…');
  await loadVision();
  const options = {
    baseOptions: { modelAssetPath: handModel },
    runningMode: 'VIDEO',
    numHands: 1,
    minHandDetectionConfidence: 0.55,
    minHandPresenceConfidence: 0.55,
    minTrackingConfidence: 0.55
  };

  try {
    handLandmarker = await visionModule.HandLandmarker.createFromOptions(visionFiles, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: 'GPU' }
    });
  } catch (gpuError) {
    console.warn('GPU hand tracking unavailable; retrying on CPU.', gpuError);
    handLandmarker = await visionModule.HandLandmarker.createFromOptions(visionFiles, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: 'CPU' }
    });
  }
  return handLandmarker;
}

function pointDistance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function classifyHandGesture(landmarks) {
  if (!landmarks) return 'none';

  const wrist = landmarks[0];
  const fingers = [[8, 6], [12, 10], [16, 14], [20, 18]];
  const extendedCount = fingers.reduce((count, [tipIndex, pipIndex]) => {
    const tipDistance = pointDistance(landmarks[tipIndex], wrist);
    const pipDistance = pointDistance(landmarks[pipIndex], wrist);
    return count + (tipDistance > pipDistance * 1.12 ? 1 : 0);
  }, 0);

  if (extendedCount >= 3) return 'open';
  if (extendedCount <= 1) return 'fist';
  return null;
}

function updateHandGesture(landmarks) {
  const detectedGesture = classifyHandGesture(landmarks);
  if (detectedGesture === null) {
    handGestureCandidate = handGesture;
    handGestureCandidateFrames = 0;
    return;
  }

  if (detectedGesture !== handGestureCandidate) {
    handGestureCandidate = detectedGesture;
    handGestureCandidateFrames = 1;
    return;
  }

  handGestureCandidateFrames += 1;
  if (handGestureCandidateFrames < handGestureConfirmFrames || detectedGesture === handGesture) return;

  const previousGesture = handGesture;
  handGesture = detectedGesture;
  if (previousGesture === 'fist') window.dogCameraHoldEnd();
  if (handGesture === 'fist') {
    window.dogCameraHoldStart().catch((error) => {
      console.error('Could not start the camera hold:', error);
      setCameraStatus('握拳互动启动失败，请点击大狗后重试。', 'error');
    });
  }
}

function measureRange(samples, key) {
  const values = samples.map((sample) => sample[key]);
  return Math.max(...values) - Math.min(...values);
}

function measureTravel(samples, key) {
  return samples.slice(1).reduce((travel, sample, index) => {
    return travel + Math.abs(sample[key] - samples[index][key]);
  }, 0);
}

function detectHeadGesture(landmarks, now) {
  const leftEye = landmarks[33];
  const rightEye = landmarks[263];
  const nose = landmarks[1];
  const eyeWidth = pointDistance(leftEye, rightEye);
  if (eyeWidth < 0.04) {
    headPoseSamples = [];
    return;
  }

  const eyeCenterX = (leftEye.x + rightEye.x) / 2;
  const eyeCenterY = (leftEye.y + rightEye.y) / 2;
  const pose = {
    yaw: (nose.x - eyeCenterX) / eyeWidth,
    pitch: (nose.y - eyeCenterY) / eyeWidth,
    time: now
  };
  headPoseSamples = headPoseSamples.filter((sample) => now - sample.time <= headGestureWindowMs);
  headPoseSamples.push(pose);

  if (headPoseSamples.length < 6 || now - lastHeadWiggleAt < headGestureCooldownMs) return;

  const yawRange = measureRange(headPoseSamples, 'yaw');
  const pitchRange = measureRange(headPoseSamples, 'pitch');
  const yawTravel = measureTravel(headPoseSamples, 'yaw');
  const pitchTravel = measureTravel(headPoseSamples, 'pitch');
  let axis;

  if (yawRange >= 0.16 && yawTravel >= yawRange * 1.5 && yawRange > pitchRange * 1.1) {
    axis = 'h';
  } else if (pitchRange >= 0.14 && pitchTravel >= pitchRange * 1.5 && pitchRange > yawRange * 1.1) {
    axis = 'v';
  }

  if (axis) {
    lastHeadWiggleAt = now;
    headPoseSamples = [pose];
    window.dogCameraWiggle(axis);
  }
}

function detectMouth() {
  if (!cameraRunning) return;
  if (cameraVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    window.requestAnimationFrame(detectMouth);
    return;
  }

  try {
    const result = faceLandmarker.detectForVideo(cameraVideo, performance.now());
    const landmarks = result.faceLandmarks?.[0];
    if (handLandmarker) {
      const hands = handLandmarker.detectForVideo(cameraVideo, performance.now()).landmarks;
      updateHandGesture(hands?.[0]);
    }
    if (!landmarks) {
      setCameraStatus(handGesture === 'fist'
        ? '握拳按住，大狗低吼中；张开手掌触发叫声！'
        : handGestureAvailable
          ? '没有看到人脸，请看向镜头。'
          : '握拳识别不可用；请看向镜头使用嘴型和头部互动。',
      handGestureAvailable ? '' : 'error');
      mouthWasOpen = false;
      headPoseSamples = [];
    } else {
      const mouthGap = pointDistance(landmarks[13], landmarks[14]);
      const mouthWidth = pointDistance(landmarks[78], landmarks[308]);
      const openingRatio = mouthGap / mouthWidth;
      const isMouthOpen = mouthWasOpen ? openingRatio > 0.13 : openingRatio > 0.2;
      const now = performance.now();

      detectHeadGesture(landmarks, now);
      const handStatus = handGesture === 'fist'
        ? '握拳按住，大狗低吼中；张开手掌触发叫声！'
        : handGesture === 'open'
          ? '识别到张开手掌；握拳可让大狗低吼。'
          : handGestureAvailable
            ? null
            : '握拳识别不可用；仍可张嘴、点头或摇头互动。';
      setCameraStatus(handStatus || (isMouthOpen ? '看到你张嘴啦，大狗跟着叫！' : '张嘴、点头、摇头或握拳试试。'), handGestureAvailable ? 'ready' : 'error');
      if (isMouthOpen && handGesture !== 'open' && !mouthWasOpen && now - lastBarkAt > 850) {
        lastBarkAt = now;
        window.dogCameraBark().catch((error) => {
          console.error('Could not trigger the camera bark:', error);
          setCameraStatus('叫声启动失败，请点击大狗后重试。', 'error');
        });
      }
      mouthWasOpen = isMouthOpen;
    }
  } catch (error) {
    console.error('Camera gesture detection failed:', error);
    stopCamera(false);
    setCameraStatus('摄像头手势识别失败，请关闭摄像头后重试。', 'error');
    return;
  }

  window.requestAnimationFrame(detectMouth);
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setCameraStatus('请在 HTTPS 或 localhost 页面开启摄像头。', 'error');
    return;
  }

  cameraButton.disabled = true;
  cameraButton.textContent = '正在开启…';
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }
    });
    cameraVideo.srcObject = cameraStream;
    await cameraVideo.play();
    await loadFaceLandmarker();
    try {
      await loadHandLandmarker();
      handGestureAvailable = true;
    } catch (error) {
      console.error('Could not load the hand gesture model:', error);
      handGestureAvailable = false;
    }

    cameraRunning = true;
    cameraWidget.classList.add('is-live');
    cameraButton.textContent = '关闭摄像头';
    setCameraStatus(
      handGestureAvailable
        ? '摄像头已开启，张嘴、点头、摇头或握拳试试。'
        : '握拳识别模型加载失败；嘴型和头部互动仍可使用。',
      handGestureAvailable ? 'ready' : 'error'
    );
    window.requestAnimationFrame(detectMouth);
  } catch (error) {
    console.error('Could not start camera:', error);
    stopCamera(false);
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
      setCameraStatus('没有摄像头权限，请在浏览器设置中允许。', 'error');
    } else if (error.name === 'NotFoundError') {
      setCameraStatus('没有找到可用的摄像头。', 'error');
    } else {
      setCameraStatus('摄像头或识别模型启动失败，请检查网络后重试。', 'error');
    }
  } finally {
    cameraButton.disabled = false;
  }
}

function stopCamera(resetMessage = true) {
  cameraRunning = false;
  mouthWasOpen = false;
  if (handGesture === 'fist') window.dogCameraHoldEnd();
  handGesture = 'none';
  handGestureCandidate = 'none';
  handGestureCandidateFrames = 0;
  headPoseSamples = [];
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = undefined;
  }
  cameraVideo.srcObject = null;
  cameraWidget.classList.remove('is-live');
  cameraButton.textContent = '开启摄像头互动';
  if (resetMessage) setCameraStatus('摄像头已关闭。');
}

cameraButton.addEventListener('click', () => {
  if (cameraRunning) stopCamera();
  else startCamera();
});

window.addEventListener('pagehide', () => stopCamera(false));
