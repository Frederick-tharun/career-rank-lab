"use strict";

const form = document.querySelector("#search-form");
if (form) {
  const updateQuery = () => {
    const resume = form.elements.mode.value === "resume";
    document.querySelector("#query-label").textContent = resume ? "Paste résumé text" : "What are you looking for?";
    form.elements.query.placeholder = resume ? "Paste the relevant experience and skills, without contact details." : "e.g. Python, RAG and search relevance evaluation";
  };
  form.elements.mode.addEventListener("change", updateQuery);
  updateQuery();
}
if (document.body.dataset.searched === "true") {
  document.querySelector("#results-title").focus();
}

document.addEventListener("submit", async event => {
  const save = event.target;
  if (!save.matches(".save-form") || typeof fetch !== "function") return;
  event.preventDefault();
  const button = save.querySelector("button");
  if (button.disabled) return;
  const wanted = save.elements.wanted.value === "1";
  const status = document.querySelector("#save-status");
  button.disabled = true;
  try {
    const response = await fetch(save.action, {
      method: "POST",
      headers: {Accept: "application/json"},
      body: new URLSearchParams(new FormData(save)),
    });
    if (!response.ok) throw new Error("Save failed");
    const {count} = await response.json();
    document.querySelector("#saved-count").textContent = count;
    status.hidden = false;
    status.textContent = wanted ? "Job saved to your shortlist." : "Job removed from your shortlist.";
    if (!wanted && document.body.dataset.view === "saved") {
      const card = save.closest(".job");
      const next = card.nextElementSibling || card.previousElementSibling;
      card.remove();
      const list = document.querySelector("#job-list");
      if (!list.childElementCount) list.append(document.querySelector("#empty-shortlist").content.cloneNode(true));
      document.querySelector(".results-head p").textContent = count === 1 ? "1 saved job" : `${count} saved jobs`;
      (next?.querySelector(".save-button") || document.querySelector("#results-title")).focus();
    } else {
      save.elements.wanted.value = wanted ? "0" : "1";
      button.setAttribute("aria-pressed", String(wanted));
      button.querySelector("span").textContent = wanted ? "Saved" : "Save job";
    }
  } catch {
    status.hidden = false;
    status.textContent = "Couldn’t update your shortlist. Try again or reload the page.";
  } finally {
    button.disabled = false;
  }
});
