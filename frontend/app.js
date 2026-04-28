// Store & retrieve metadata globally
export function saveMetadata(data) {
  localStorage.setItem("aeromed_metadata", JSON.stringify(data));
}

export function getMetadata() {
  return JSON.parse(localStorage.getItem("aeromed_metadata")) || {};
}

// Pre-fill form if exists
export function fillMetadataForm() {
  const data = getMetadata();
  if (!data) return;

  ["age","gender","height","weight","bp_sys","bp_dia","bp_type","bp2_sys","bp2_dia"].forEach(id => {
    if (document.getElementById(id) && data[id]) {
      document.getElementById(id).value = data[id];
    }
  });
}