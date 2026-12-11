const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const processBtn = document.getElementById("processBtn");
const yoloToggle = document.getElementById("yoloToggle");
const sliderRange = document.getElementById("sliderRange");
const comparisonContainer = document.getElementById("comparisonContainer");

let selectedFile = null;
let lastResponse = null;

// Sürükle-bırak ve dosya seçimi
dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    handleFileSelect(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleFileSelect(e.target.files[0]);
  }
});

function handleFileSelect(file) {
  selectedFile = file;
  dropZone.querySelector("p").textContent = `Seçilen dosya: ${file.name}`;
  processBtn.disabled = false;
}

// Slider kaydırma kontrolü
sliderRange.addEventListener("input", (e) => {
  comparisonContainer.style.setProperty("--pos", `${e.target.value}%`);
});

// YOLO kutularını aç/kapa
yoloToggle.addEventListener("change", () => {
  if (lastResponse) {
    updateViewerImages();
  }
});

function updateViewerImages() {
  const showYolo = yoloToggle.checked;
  document.getElementById("imgBefore").src = showYolo
    ? lastResponse.lr_yolo_image
    : lastResponse.lr_image;
  document.getElementById("imgAfter").src = showYolo
    ? lastResponse.sr_yolo_image
    : lastResponse.sr_image;
}

function renderDetections(listEl, items) {
  listEl.innerHTML = "";
  if (!items || items.length === 0) {
    listEl.innerHTML = `<li style="color:#94a3b8;">Tespit yok</li>`;
    return;
  }
  items.forEach((d) => {
    const li = document.createElement("li");
    li.textContent = `${d.sinif.toUpperCase()} — %${d.guven}`;
    listEl.appendChild(li);
  });
}

// Backend API'ye görüntüyü gönder
processBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  document.getElementById("placeholderState").classList.add("hidden");
  document.getElementById("comparisonWrapper").classList.add("hidden");
  document.getElementById("loaderState").classList.remove("hidden");
  processBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/api/restore", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    lastResponse = data;

    // Mod rozetini güncelle
    const badge = document.getElementById("modeBadge");
    if (data.mode === "production") {
      badge.textContent = "Canlı Model Aktif (GAN + YOLOv8m)";
      badge.className = "badge badge-prod";
    } else {
      badge.textContent = "Test Modu (Ağırlıklar Bekleniyor)";
      badge.className = "badge badge-mock";
    }

    // Görselleri ve metrikleri yerleştir
    updateViewerImages();
    document.getElementById("resStat").textContent = `${data.input_res} → ${data.output_res}`;
    document.getElementById("timeStat").textContent = `${data.inference_ms} ms`;

    renderDetections(document.getElementById("lrDetList"), data.detections.lr);
    renderDetections(document.getElementById("srDetList"), data.detections.sr);

    // İndirme bağlantısını saf onarılmış görsele bağla
    document.getElementById("downloadBtn").href = data.sr_image;

    document.getElementById("loaderState").classList.add("hidden");
    document.getElementById("comparisonWrapper").classList.remove("hidden");
    document.getElementById("metricsBox").classList.remove("hidden");
  } catch (err) {
    alert("Sunucu ile iletişim kurulurken hata oluştu: " + err.message);
    document.getElementById("loaderState").classList.add("hidden");
    document.getElementById("placeholderState").classList.remove("hidden");
  } finally {
    processBtn.disabled = false;
  }
});