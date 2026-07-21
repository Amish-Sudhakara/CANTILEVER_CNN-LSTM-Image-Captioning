(() => {
  const form = document.getElementById("caption-form");
  const input = document.getElementById("image-input");
  const dropZone = document.getElementById("drop-zone");
  const preview = document.getElementById("client-preview");
  const button = document.getElementById("submit-button");
  if (!form || !input || !dropZone || !preview || !button) return;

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
  form.addEventListener("submit", () => {
    button.disabled = true;
    button.querySelector(".button-label").hidden = true;
    button.querySelector(".button-loading").hidden = false;
  });
})();
