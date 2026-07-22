(() => {
  const form = document.getElementById("caption-form");
  const input = document.getElementById("image-input");
  const dropZone = document.getElementById("drop-zone");
  const preview = document.getElementById("client-preview");
  const button = document.getElementById("submit-button");
  const buttonLabel = button?.querySelector(".button-label");
  const buttonLoading = button?.querySelector(".button-loading");
  const resultPanel = document.getElementById("result-panel");
  const resultSuccess = document.getElementById("result-success");
  const resultError = document.getElementById("result-error");
  const resultErrorMessage = document.getElementById("result-error-message");
  const emptyResult = document.getElementById("empty-result");
  const resultImage = document.getElementById("result-image");
  const resultCaption = document.getElementById("result-caption");
  const resultMethod = document.getElementById("result-method");
  const resultDuration = document.getElementById("result-duration");
  const resultMetadata = document.getElementById("result-metadata");
  const resetButton = document.getElementById("reset-button");
  if (!form || !input || !dropZone || !preview || !button || !buttonLabel ||
      !buttonLoading || !resultPanel || !resultSuccess || !resultError ||
      !resultErrorMessage || !emptyResult || !resultImage || !resultCaption ||
      !resultMethod || !resultDuration || !resultMetadata || !resetButton) return;

  const methodLabels = {
    raw_greedy: "Raw greedy",
    constrained_greedy: "Constrained greedy",
    beam_search: "Beam search · width 3",
  };

  const setLoading = (loading) => {
    button.disabled = loading;
    buttonLabel.hidden = loading;
    buttonLoading.hidden = !loading;
    resultPanel.setAttribute("aria-busy", String(loading));
  };

  const showError = (message) => {
    resultSuccess.hidden = true;
    emptyResult.hidden = true;
    resultErrorMessage.textContent = message;
    resultError.hidden = false;
  };

  const showResult = (payload) => {
    const metadata = payload.image_metadata || {};
    resultError.hidden = true;
    emptyResult.hidden = true;
    resultImage.src = preview.src;
    resultCaption.textContent = `“${payload.caption}”`;
    resultMethod.textContent = methodLabels[payload.method] || payload.method;
    resultDuration.textContent = `${Number(payload.duration_seconds).toFixed(2)} s`;
    resultMetadata.textContent = `${metadata.width} × ${metadata.height} · ${metadata.format}`;
    resultSuccess.hidden = false;
  };

  const showPreview = (file) => {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.addEventListener("load", () => {
      preview.src = reader.result;
      preview.hidden = false;
      dropZone.classList.add("has-preview");
    });
    reader.readAsDataURL(file);
  };

  input.addEventListener("change", () => showPreview(input.files[0]));
  ["dragenter", "dragover"].forEach((eventName) => dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  }));
  ["dragleave", "drop"].forEach((eventName) => dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  }));
  dropZone.addEventListener("drop", (event) => {
    if (!event.dataTransfer.files.length) return;
    const transfer = new DataTransfer();
    transfer.items.add(event.dataTransfer.files[0]);
    input.files = transfer.files;
    showPreview(input.files[0]);
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (button.disabled) return;

    setLoading(true);
    try {
      const response = await fetch("/predict", {
        method: "POST",
        body: new FormData(form),
        headers: { Accept: "application/json" },
      });
      let payload;
      try {
        payload = await response.json();
      } catch (_error) {
        throw new Error("The server returned an unreadable response. Please try again.");
      }
      if (!response.ok || !payload.ok) {
        throw new Error(payload.error || "Caption generation failed. Please try again.");
      }
      showResult(payload);
    } catch (error) {
      showError(error instanceof Error ? error.message : "Caption generation failed. Please try again.");
    } finally {
      setLoading(false);
    }
  });

  resetButton.addEventListener("click", () => {
    form.reset();
    input.value = "";
    preview.removeAttribute("src");
    preview.hidden = true;
    dropZone.classList.remove("has-preview");
    resultImage.removeAttribute("src");
    resultSuccess.hidden = true;
    resultError.hidden = true;
    emptyResult.hidden = false;
    input.focus();
  });
})();
