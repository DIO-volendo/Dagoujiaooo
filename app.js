const cameraWidget = document.querySelector('#cameraWidget');
const cameraVideo = document.querySelector('#cameraVideo');
const cameraButton = document.querySelector('#cameraButton');
const cameraStatus = document.querySelector('#cameraStatus');

const visionVersion = '0.10.21';
const wasmFiles = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${visionVersion}/wasm`;
const faceModel = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

let faceLandmarker;
let cameraStream;
let cameraRunning = false;
let processingFrame = false;
let mouthWasOpen = false;
let lastBarkAt = 0;

function setCameraStatus(message, state = '') {
  cameraStatus.textContent = message;
  cameraStatus.dataset.state = state;
}

async function loadFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;

  setCameraStatus('正在准备嘴型识别…');
  const vision = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${visionVersion}/+esm`);
  const files = await vision.FilesetResolver.forVisionTasks(wasmFiles);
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
    faceLandmarker = await vision.FaceLandmarker.createFromOptions(files, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: 'GPU' }
    });
  } catch (gpuError) {
    console.warn('GPU face tracking unavailable; retrying on CPU.', gpuError);
    faceLandmarker = await vision.FaceLandmarker.createFromOptions(files, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: 'CPU' }
    });
  }
  return faceLandmarker;
}

function pointDistance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function detectMouth() {
  if (!cameraRunning) return;
  if (cameraVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || processingFrame) {
    window.requestAnimationFrame(detectMouth);
    return;
  }

  processingFrame = true;
  try {
    const result = faceLandmarker.detectForVideo(cameraVideo, performance.now());
    const landmarks = result.faceLandmarks?.[0];
    if (!landmarks) {
      setCameraStatus('没有看到人脸，请看向镜头。');
      mouthWasOpen = false;
    } else {
      const mouthGap = pointDistance(landmarks[13], landmarks[14]);
      const mouthWidth = pointDistance(landmarks[78], landmarks[308]);
      const openingRatio = mouthGap / mouthWidth;
      const isMouthOpen = mouthWasOpen ? openingRatio > 0.13 : openingRatio > 0.2;
      const now = performance.now();

      setCameraStatus(isMouthOpen ? '看到你张嘴啦，大狗跟着叫！' : '看着镜头，试着张大嘴巴。', 'ready');
      if (isMouthOpen && !mouthWasOpen && now - lastBarkAt > 850) {
        lastBarkAt = now;
        window.dogCameraBark().catch((error) => {
          console.error('Could not trigger the camera bark:', error);
          setCameraStatus('叫声启动失败，请点击大狗后重试。', 'error');
        });
      }
      mouthWasOpen = isMouthOpen;
    }
  } catch (error) {
    console.error('Face detection failed:', error);
    stopCamera(false);
    setCameraStatus('嘴型识别失败，请关闭摄像头后重试。', 'error');
    return;
  } finally {
    processingFrame = false;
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

    cameraRunning = true;
    cameraWidget.classList.add('is-live');
    cameraButton.textContent = '关闭摄像头';
    setCameraStatus('摄像头已开启，张嘴试试。', 'ready');
    window.requestAnimationFrame(detectMouth);
  } catch (error) {
    console.error('Could not start camera:', error);
    stopCamera(false);
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
      setCameraStatus('没有摄像头权限，请在浏览器设置中允许。', 'error');
    } else if (error.name === 'NotFoundError') {
      setCameraStatus('没有找到可用的摄像头。', 'error');
    } else {
      setCameraStatus('摄像头或嘴型识别启动失败，请检查网络后重试。', 'error');
    }
  } finally {
    cameraButton.disabled = false;
  }
}

function stopCamera(resetMessage = true) {
  cameraRunning = false;
  mouthWasOpen = false;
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
