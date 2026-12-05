const labels = ["hello", "yes", "no", "thanks", "iloveyou", "please"];

const video = document.getElementById("webcam");
const overlay = document.getElementById("overlay");
const context = overlay.getContext("2d");
const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");
const placeholder = document.getElementById("cameraPlaceholder");
const status = document.getElementById("status");
const prediction = document.getElementById("prediction");
const confidence = document.getElementById("confidence");
const confidenceBar = document.getElementById("confidenceBar");

let model = null;
let stream = null;
let animationFrame = null;
let inferenceBusy = false;

function setStatus(text, mode = "") {
  status.className = `status ${mode}`.trim();
  status.querySelector("span:last-child").textContent = text;
}

function formatLabel(label) {
  if (label === "iloveyou") return "I Love You";
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function getOutputTensor(outputs, outputIndex) {
  if (!outputs) return null;
  if (Array.isArray(outputs)) return outputs[outputIndex] || null;

  const keys = Object.keys(outputs);
  if (outputIndex === 0) {
    return outputs.detection_boxes || outputs.boxes || outputs[keys[0]] || null;
  }
  if (outputIndex === 1) {
    for (const key of ["detection_scores", "scores", "Identity_2:0", "Identity_2"]) {
      if (outputs[key]) return outputs[key];
    }
  }
  if (outputIndex === 2) {
    for (const key of ["detection_classes", "classes", "Identity_4:0", "Identity_4"]) {
      if (outputs[key]) return outputs[key];
    }
  }
  if (outputIndex === 3) {
    return outputs.num_detections || outputs.numDetections || null;
  }
  return null;
}

async function loadModel() {
  try {
    model = await tf.loadGraphModel("./my_ssd_mobnet/tfjsexport/model.json");
    setStatus("Model ready", "status-ready");
    startButton.disabled = false;
  } catch (error) {
    console.error(error);
    setStatus("Model failed", "status-error");
    startButton.disabled = true;
  }
}

function resizeOverlay() {
  const rect = video.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  overlay.width = Math.round(rect.width * scale);
  overlay.height = Math.round(rect.height * scale);
  context.setTransform(scale, 0, 0, scale, 0, 0);
}

async function startCamera() {
  if (!model) return;

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    placeholder.classList.add("hidden");
    startButton.disabled = true;
    stopButton.disabled = false;
    setStatus("Camera active", "status-ready");
    resizeOverlay();
    detectFrame();
  } catch (error) {
    console.error(error);
    setStatus("Camera blocked", "status-error");
  }
}

function stopCamera() {
  if (animationFrame) cancelAnimationFrame(animationFrame);
  animationFrame = null;
  inferenceBusy = false;

  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
  stream = null;
  video.srcObject = null;
  placeholder.classList.remove("hidden");
  startButton.disabled = false;
  stopButton.disabled = true;
  prediction.textContent = "Waiting";
  confidence.textContent = "--%";
  confidenceBar.style.width = "0";
  context.clearRect(0, 0, overlay.width, overlay.height);
  setStatus("Model ready", "status-ready");
}

async function detectFrame() {
  if (!stream || video.readyState < 2) {
    animationFrame = requestAnimationFrame(detectFrame);
    return;
  }

  if (!inferenceBusy) {
    inferenceBusy = true;
    const input = tf.browser.fromPixels(video).expandDims(0).cast("uint8");

    try {
      const outputs = await model.executeAsync({ input_tensor: input });

      const boxes = getOutputTensor(outputs, 0);
      const scores = getOutputTensor(outputs, 1);
      const classes = getOutputTensor(outputs, 2);
      const countTensor = getOutputTensor(outputs, 3);

      const boxData = await boxes.data();
      const scoreData = await scores.data();
      const classData = await classes.data();
      const countData = countTensor ? await countTensor.data() : null;
      const count = countData ? Math.min(10, Math.floor(countData[0])) : 10;

      drawDetections(boxData, scoreData, classData, count);

      tf.dispose([boxes, scores, classes, countTensor, input]);
    } catch (error) {
      console.error(error);
      setStatus("Inference error", "status-error");
    } finally {
      inferenceBusy = false;
    }
  }

  animationFrame = requestAnimationFrame(detectFrame);
}

function drawDetections(boxData, scoreData, classData, count) {
  resizeOverlay();
  const rect = overlay.getBoundingClientRect();
  context.clearRect(0, 0, rect.width, rect.height);

  let best = null;

  for (let index = 0; index < count; index += 1) {
    const score = scoreData[index];
    if (score < 0.5) continue;

    const classId = Math.round(classData[index]);
    const labelIndex = classId - 1;
    if (labelIndex < 0 || labelIndex >= labels.length) continue;

    const [top, left, bottom, right] = [
      boxData[index * 4],
      boxData[index * 4 + 1],
      boxData[index * 4 + 2],
      boxData[index * 4 + 3],
    ];

    let x = left * rect.width;
    const y = top * rect.height;
    const width = (right - left) * rect.width;
    const height = (bottom - top) * rect.height;

    x = rect.width - x - width;

    context.strokeStyle = "#818cf8";
    context.lineWidth = 3;
    context.strokeRect(x, y, width, height);

    const label = formatLabel(labels[labelIndex]);
    context.font = "700 16px Inter, Segoe UI, sans-serif";
    const textWidth = context.measureText(label).width;
    context.fillStyle = "#6366f1";
    context.fillRect(x, Math.max(0, y - 30), textWidth + 70, 30);
    context.fillStyle = "#ffffff";
    context.fillText(`${label} ${(score * 100).toFixed(0)}%`, x + 8, Math.max(17, y - 9));

    if (!best || score > best.score) {
      best = { label, score };
    }
  }

  if (best) {
    prediction.textContent = best.label;
    confidence.textContent = `${(best.score * 100).toFixed(0)}%`;
    confidenceBar.style.width = `${Math.round(best.score * 100)}%`;
  } else {
    prediction.textContent = "Waiting";
    confidence.textContent = "--%";
    confidenceBar.style.width = "0";
  }
}

startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", stopCamera);
window.addEventListener("resize", resizeOverlay);

startButton.disabled = true;
loadModel();
