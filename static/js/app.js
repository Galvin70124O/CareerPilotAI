/* CareerPilot AI - page behaviour (no framework).
   1. Theme toggle        4. Loading state      7. What-If Simulator
   2. Tabs                5. Microphone         8. Results bar ("Edit skills")
                                                9. Download report (PDF)
   3. Drop zone           6. Scroll to results  10. Job description match
                                                11. Compare with another version */
(function () {
  "use strict";

  var MAX_BYTES = 2 * 1024 * 1024;
  var ALLOWED = ["pdf", "docx", "txt"];
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var $ = function (selector, root) { return (root || document).querySelector(selector); };
  var CAREERS = document.body.dataset.careerCount + " careers";   // set by the server (index.html)
  var $$ = function (selector, root) { return Array.prototype.slice.call((root || document).querySelectorAll(selector)); };

  /* ---------- 1. Theme toggle (remembered in localStorage) ---------- */
  function setTheme(theme, remember) {
    document.documentElement.setAttribute("data-theme", theme);
    // the phone's status bar follows the page, also when the theme differs from the system's
    $$('meta[name="theme-color"]').forEach(function (meta) { meta.content = getComputedStyle(document.body).backgroundColor; });
    var toggle = $("#theme-toggle");
    if (toggle) {
      toggle.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
    }
    if (remember) {
      try { localStorage.setItem("theme", theme); } catch (e) { /* private mode: just don't remember */ }
    }
  }

  function initTheme() {
    var toggle = $("#theme-toggle");
    if (!toggle) return;
    setTheme(document.documentElement.getAttribute("data-theme") || "light", false);
    toggle.addEventListener("click", function () {
      var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      setTheme(next, true);
    });
    // Follow the system setting until the user picks a theme themselves
    var media = window.matchMedia("(prefers-color-scheme: dark)");
    var onSystemChange = function (event) {
      var saved = null;
      try { saved = localStorage.getItem("theme"); } catch (e) {}
      if (!saved) setTheme(event.matches ? "dark" : "light", false);
    };
    if (media.addEventListener) media.addEventListener("change", onSystemChange);
  }

  /* ---------- 2. Tabs (ARIA tabs: click, arrow keys, Home/End) ---------- */
  var selectTab = function () {};   // set by initTabs, also used by "Edit skills"

  function initTabs() {
    var tabs = $$('[role="tab"]');
    if (!tabs.length) return;

    function select(tab, focus) {
      tabs.forEach(function (other) {
        var selected = other === tab;
        other.setAttribute("aria-selected", selected ? "true" : "false");
        other.tabIndex = selected ? 0 : -1;
        document.getElementById(other.getAttribute("aria-controls")).hidden = !selected;
      });
      if (focus) tab.focus();
    }
    selectTab = select;

    tabs.forEach(function (tab, index) {
      tab.addEventListener("click", function () { select(tab, false); });
      tab.addEventListener("keydown", function (event) {
        var next = null;
        if (event.key === "ArrowRight") next = tabs[(index + 1) % tabs.length];
        if (event.key === "ArrowLeft") next = tabs[(index - 1 + tabs.length) % tabs.length];
        if (event.key === "Home") next = tabs[0];
        if (event.key === "End") next = tabs[tabs.length - 1];
        if (next) { event.preventDefault(); select(next, true); }
      });
    });
  }

  /* ---------- 3. Drop zone: click or drop a file, then analyze right away ---------- */
  function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function checkFile(file) {
    var extension = file.name.split(".").pop().toLowerCase();
    if (ALLOWED.indexOf(extension) === -1) return "Please choose a PDF, DOCX or TXT file.";
    // "2.0 MB" can round down to the limit itself, so don't print the size here
    if (file.size > MAX_BYTES) return "This file is over the 2 MB limit. Save a smaller copy (for example, without images) and try again.";
    return "";
  }

  function initDropzone() {
    var zone = $("[data-dropzone]");
    var input = $("#resume_file");
    var form = $("#analyze-form");
    var errorBox = $("#upload-error");
    if (!zone || !input || !form) return;

    function useFile(file) {
      var problem = checkFile(file);
      errorBox.textContent = problem;
      if (problem) {
        zone.classList.remove("has-file");
        input.value = "";
        return;
      }
      $("[data-file-name]", zone).textContent = file.name;
      $("[data-file-size]", zone).textContent = formatSize(file.size) + " · analyzing…";
      zone.classList.add("has-file");
      $("#input_text").value = "";   // the server uses the file when there is one
      startLoading("Reading " + file.name + " and comparing it with " + CAREERS);
      form.submit();                 // one step: picking a file analyzes it
    }

    input.addEventListener("change", function () {
      if (input.files && input.files[0]) useFile(input.files[0]);
    });

    ["dragenter", "dragover"].forEach(function (name) {
      zone.addEventListener(name, function (event) {
        event.preventDefault();
        zone.classList.add("is-dragover");
      });
    });
    ["dragleave", "dragend", "drop"].forEach(function (name) {
      zone.addEventListener(name, function () { zone.classList.remove("is-dragover"); });
    });
    zone.addEventListener("drop", function (event) {
      event.preventDefault();
      var files = event.dataTransfer && event.dataTransfer.files;
      if (!files || !files.length) return;
      try { input.files = files; } catch (e) { /* very old browsers: the file can't be attached */ }
      useFile(files[0]);
    });
  }

  /* ---------- 4. Loading state: animated step list + disabled buttons ---------- */
  var STEP_MS = 900;   // time per step; the real answer usually arrives in 1-3 seconds

  function setStep(step, state) {
    step.setAttribute("data-step", state);
    $(".loading-step-state", step).textContent = state === "done" ? "done" : state === "active" ? "in progress" : "waiting";
  }

  // Move through "Reading your resume -> Matching N careers -> ...". The last step stays
  // "in progress" until the server's answer (the results page) arrives.
  function runSteps() {
    var steps = $$("[data-loading-steps] .loading-step");
    if (!steps.length) return;
    var current = 0;
    steps.forEach(function (step, i) { setStep(step, i === 0 ? "active" : "pending"); });
    var timer = setInterval(function () {
      if (current >= steps.length - 1) { clearInterval(timer); return; }
      setStep(steps[current], "done");
      current += 1;
      setStep(steps[current], "active");
      $("[data-loading-status]").textContent = $(".loading-step-label", steps[current]).textContent + "…";
    }, STEP_MS);
  }

  function startLoading(message) {
    var loading = $("#loading");
    var results = $("#results");
    var preview = $(".preview");
    if (results) results.hidden = true;
    if (preview) preview.hidden = true;
    if (loading) {
      if (message) $("[data-loading-status]", loading).textContent = message;
      loading.hidden = false;
      loading.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
      runSteps();
    }
    var form = $("#analyze-form");
    if (form) form.setAttribute("aria-busy", "true");
    // Wait until the browser has collected the form data: a button that is already disabled
    // would be left out (and the "sample" button's value is what tells the server to use the sample)
    setTimeout(function () {
      $$("#analyze-form button[type=submit]").forEach(function (button) {
        button.disabled = true;
        button.classList.add("is-loading");
        var label = $("[data-button-label]", button);
        if (label) {
          label.setAttribute("data-idle-label", label.textContent);
          label.textContent = "Analyzing…";
        }
      });
    }, 0);
  }

  function initForm() {
    var form = $("#analyze-form");
    if (!form) return;
    form.addEventListener("submit", function (event) {
      var textPanel = $("#panel-text");
      var text = $("#input_text").value.trim();
      // "Try with a sample resume": the server reads the built-in sample, nothing to check here
      if (event.submitter && event.submitter.name === "sample") {
        startLoading("Reading the sample resume and comparing it with " + CAREERS);
        return;
      }
      // Typing tab: don't send an empty form
      if (textPanel && !textPanel.hidden && !text) {
        event.preventDefault();
        $("#input_text").focus();
        return;
      }
      startLoading(textPanel && !textPanel.hidden ? "Comparing your skills with " + CAREERS : null);
    });
    // Coming back with the Back button: undo the loading state
    window.addEventListener("pageshow", function (event) {
      if (!event.persisted) return;
      $("#loading").hidden = true;
      $$("#analyze-form button[type=submit]").forEach(function (button) {
        button.disabled = false;
        button.classList.remove("is-loading");
        var label = $("[data-button-label]", button);
        if (label && label.getAttribute("data-idle-label")) label.textContent = label.getAttribute("data-idle-label");
      });
    });
  }

  /* ---------- 5. Microphone: speech to text (Chrome / Edge) ---------- */
  function initMic() {
    var button = $("#mic-button");
    var status = $("#mic-status");
    var textarea = $("#input_text");
    if (!button) return;
    var Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) {
      button.disabled = true;
      button.title = "Speech input works in Chrome and Edge";
      return;
    }
    var recognition = null;

    function stop(message) {
      button.setAttribute("aria-pressed", "false");
      $("[data-mic-label]", button).textContent = "Speak";
      status.textContent = message || "";
    }

    button.addEventListener("click", function () {
      if (button.getAttribute("aria-pressed") === "true") {
        if (recognition) recognition.stop();
        stop();
        return;
      }
      recognition = new Recognition();
      recognition.lang = "en-US";
      recognition.interimResults = false;
      recognition.maxAlternatives = 1;
      recognition.onresult = function (event) {
        var spoken = event.results[0][0].transcript;
        textarea.value += (textarea.value.trim() ? ", " : "") + spoken;
        stop("Added: " + spoken);
      };
      recognition.onerror = function (event) {
        stop(event.error === "not-allowed" ? "Microphone access was blocked." : "Didn't catch that, try again.");
      };
      recognition.onend = function () {
        if (button.getAttribute("aria-pressed") === "true") stop();
      };
      button.setAttribute("aria-pressed", "true");
      $("[data-mic-label]", button).textContent = "Stop";
      status.textContent = "Listening…";
      recognition.start();
    });
  }

  /* ---------- 6. Scroll to results after an analysis ---------- */
  function initResults() {
    var results = $("#results");
    if (!results) return;
    results.focus({ preventScroll: true });   // screen readers start at the results
    results.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  }

  /* ---------- 7. What-If Simulator: POST /api/simulate, show before -> after ---------- */
  function deltaBadge(before, after, unit) {
    var change = after - before;
    var badge = document.createElement("span");
    if (change === 0) {
      badge.className = "badge";
      badge.textContent = "no change";
    } else {
      badge.className = "badge " + (change > 0 ? "badge-up" : "badge-down");
      badge.textContent = (change > 0 ? "+" : "−") + Math.abs(change) + unit;
    }
    return badge;
  }

  function cell(row, text) {
    var td = row.insertCell();
    td.textContent = text;
    return td;
  }

  function afterCell(row, text, badge) {
    var td = row.insertCell();
    var wrap = document.createElement("span");
    wrap.className = "sim-after";
    var value = document.createElement("span");
    value.textContent = text;
    wrap.appendChild(value);
    if (badge) wrap.appendChild(badge);
    td.appendChild(wrap);
  }

  // Built with textContent (never innerHTML), so nothing from the server is treated as HTML
  function showSimulation(result) {
    var before = result.before, after = result.after;
    var table = document.createElement("table");
    table.className = "sim-table";
    var caption = table.createCaption();
    caption.className = "sr-only";
    caption.textContent = "Before and after adding " + result.added_skill_labels.join(", ");
    var head = table.createTHead().insertRow();
    ["", "Before", "After"].forEach(function (text) {
      var th = document.createElement("th");
      th.scope = "col";
      th.textContent = text;
      if (!text) th.appendChild(el("span", "sr-only", "Measure"));   // no empty header for screen readers
      head.appendChild(th);
    });
    var body = table.createTBody();

    var row = body.insertRow();
    cell(row, "Top career");
    cell(row, before.top_careers[0].label);
    var changed = before.top_careers[0].label !== after.top_careers[0].label;
    var careerBadge = null;
    if (changed) { careerBadge = document.createElement("span"); careerBadge.className = "badge badge-accent"; careerBadge.textContent = "new"; }
    afterCell(row, after.top_careers[0].label, careerBadge);

    row = body.insertRow();
    cell(row, "Confidence");
    cell(row, before.top_careers[0].percent + "%");
    afterCell(row, after.top_careers[0].percent + "%",
              changed ? null : deltaBadge(before.top_careers[0].percent, after.top_careers[0].percent, " pts"));

    row = body.insertRow();
    cell(row, "Top 3");
    var list = function (careers) { return careers.map(function (c) { return c.label + " " + c.percent + "%"; }).join(", "); };
    cell(row, list(before.top_careers));
    afterCell(row, list(after.top_careers), null);

    row = body.insertRow();
    cell(row, "Key skills for " + result.career_label);
    cell(row, before.skill_gap_percent + "%");
    afterCell(row, after.skill_gap_percent + "%", deltaBadge(before.skill_gap_percent, after.skill_gap_percent, " pts"));

    if (before.resume_score !== null) {
      row = body.insertRow();
      cell(row, "Resume score");
      cell(row, before.resume_score + " / 100");
      afterCell(row, after.resume_score + " / 100", deltaBadge(before.resume_score, after.resume_score, ""));
    }
    $("#cp-sim-result").replaceChildren(table);
  }

  function initSimulator() {
    var button = $("#cp-sim-button");
    var dataTag = $("#cp-sim-data");
    if (!button || !dataTag) return;
    var data = JSON.parse(dataTag.textContent);
    var errorBox = $("#cp-sim-error");
    var label = $("[data-button-label]", button);

    button.addEventListener("click", function () {
      var skills = $$("#sim-options input:checked").map(function (box) { return box.value; });
      errorBox.textContent = "";
      if (!skills.length) {
        errorBox.textContent = "Pick at least one skill first.";
        return;
      }
      button.disabled = true;
      button.classList.add("is-loading");
      label.textContent = "Working it out…";

      fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: data.text, career: data.career, skills: skills, is_resume: data.is_resume })
      })
        .then(function (response) {
          return response.json().then(function (body) {
            if (!response.ok) throw new Error(body.error || "Something went wrong.");
            return body;
          });
        })
        .then(showSimulation)
        .catch(function (error) { errorBox.textContent = error.message; })
        .finally(function () {
          button.disabled = false;
          button.classList.remove("is-loading");
          label.textContent = "Show the change";
        });
    });
  }

  /* ---------- 10. Job description match: POST /api/jd-match, result built with textContent ---------- */

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function jdSection(title) {
    var section = el("div", "jd-section");
    section.appendChild(el("h3", "subhead", title));
    return section;
  }

  function showJdMatch(result, box) {
    var noun = result.is_resume ? "resume" : "skills";
    var parts = [];
    if (!result.skills_total) {
      // No skill to compare (a non-English or very general ad): a percent here would read as a verdict
      parts.push(el("p", "jd-found", "This job description names no skill we know, so there is no skill match " +
        "to show. Its words overlap " + result.words_percent + "% with your " + noun + ". The match works best " +
        "with an English job ad that lists skills and tools."));
      parts.push(el("p", "jd-pdf-note", "This result is added to the PDF when you download the report."));
      box.replaceChildren.apply(box, parts);
      return;
    }
    var figure = el("p", "jd-figure");
    figure.appendChild(el("span", "jd-percent", result.percent + "%"));
    figure.appendChild(el("span", "jd-figure-label", "match with this job description"));
    parts.push(figure);
    var bar = el("progress", "bar", result.percent + "%");
    bar.max = 100;
    bar.value = result.percent;
    bar.setAttribute("aria-label", "Match: " + result.percent + "%");
    parts.push(bar);
    parts.push(el("p", "jd-parts", "Half word overlap (" + result.words_percent + "%), half skills found (" +
      result.skills_in_resume + " of " + result.skills_total + ", " + result.skills_percent + "%)."));

    var gaps = jdSection("Skills to work on, in the order the ad names them");
    gaps.appendChild(el("p", "jd-found", result.gaps.length ? result.gaps.join(", ")
      : (result.is_resume ? "Your resume names" : "Your skills include") + " every skill this job description names."));
    if (result.unproven.length) {
      var unproven = el("p", "jd-unproven");
      unproven.appendChild(el("strong", "", "Not yet proven in a project: "));
      unproven.appendChild(document.createTextNode(result.unproven.join(", ") + ". Add a project to prove them."));
      gaps.appendChild(unproven);
    }
    parts.push(gaps);

    if (result.is_resume && (result.gaps.length || result.unproven.length)) {
      var lines = jdSection("Lines to strengthen");
      if (result.suggestions.length) {
        var list = el("ul", "jd-lines");
        result.suggestions.forEach(function (pick) {
          var item = el("li");
          var lead = el("p", "jd-line-lead", "If this work used ");
          lead.appendChild(el("strong", "", pick.label));
          lead.appendChild(document.createTextNode(", name it in this line:"));
          item.appendChild(lead);
          item.appendChild(el("p", "jd-line-text", pick.line));
          list.appendChild(item);
        });
        lines.appendChild(list);
      } else {
        lines.appendChild(el("p", "jd-found", "No project or experience line is close to these skills yet. " +
          "Specific lines under Projects or Experience give this match more to work with."));
      }
      parts.push(lines);
    }

    if (result.found.length) {
      var found = jdSection("Already in your " + noun);
      found.appendChild(el("p", "jd-found", result.found.join(", ")));
      parts.push(found);
    }
    parts.push(el("p", "jd-pdf-note", "This match is added to the PDF when you download the report."));
    box.replaceChildren.apply(box, parts);
  }

  function initJdMatch() {
    var form = $("#cp-jd-form");
    var reportForm = $("[data-report-form]");
    if (!form || !reportForm) return;
    var textarea = $("#jd-text");
    var count = $("#jd-count");
    var errorBox = $("#cp-jd-error");
    var button = $("#cp-jd-button");
    var label = $("[data-button-label]", button);
    var box = $("#cp-jd-result");
    var max = Number(form.getAttribute("data-max"));
    var number = function (n) { return n.toLocaleString("en-US"); };

    // No maxlength on the field: it would silently cut a long paste. Show the count instead.
    textarea.addEventListener("input", function () {
      var over = textarea.value.length - max;
      count.textContent = number(textarea.value.length) + " / " + number(max) + " characters" +
        (over > 0 ? ", " + number(over) + " too many" : "");
      count.classList.toggle("is-over", over > 0);
    });

    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var jd = textarea.value;
      errorBox.textContent = "";
      textarea.removeAttribute("aria-invalid");
      if (!jd.trim() || jd.length > max) {
        errorBox.textContent = !jd.trim() ? "Paste a job description first."
          : "That job description is over " + number(max) + " characters. Paste just the role and requirements.";
        textarea.setAttribute("aria-invalid", "true");
        textarea.focus();
        return;
      }
      textarea.blur();   // on a phone this closes the keyboard, so the result can be seen
      button.disabled = true;
      button.classList.add("is-loading");
      label.textContent = "Checking…";
      box.setAttribute("aria-busy", "true");

      fetch("/api/jd-match", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: $("input[name=text]", reportForm).value, jd: jd,
                               is_resume: $("input[name=is_resume]", reportForm).value === "1" })
      })
        .then(jsonOrError)
        .then(function (result) {
          showJdMatch(result, box);
          $("[data-report-jd]", reportForm).value = jd;   // the PDF now includes this match
          // On a phone the result sits under the form: bring it up so the tap visibly did something
          if (box.getBoundingClientRect().top > window.innerHeight * 0.6) {
            box.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
          }
        })
        .catch(function (error) {
          errorBox.textContent = error instanceof TypeError
            ? "Couldn't reach the server. Check your connection and try again." : error.message;
        })
        .finally(function () {
          button.disabled = false;
          button.classList.remove("is-loading");
          label.textContent = "Check match";
          box.removeAttribute("aria-busy");
        });
    });
  }

  // The JSON body of an /api answer, or an Error with its message (an error page is not JSON)
  function jsonOrError(response) {
    return response.json().catch(function () { return {}; }).then(function (body) {
      if (!response.ok) throw new Error(body.error || "Something went wrong. Try again in a moment.");
      return body;
    });
  }

  /* ---------- 11. Compare with another version: POST /api/compare, table built with textContent ---------- */
  function compareCell(tag, text, className, label) {
    var cell = el(tag, className, text);
    if (label) cell.setAttribute("data-label", label);   // the phone layout shows "Before: ..."
    return cell;
  }

  // Better / worse in the score-level colours; the sign or word stays, so colour is never the only cue
  function directionClass(row) {
    return row.direction ? " is-" + row.direction : "";
  }

  function showComparison(result, box, names) {
    var summary = el("div", "compare-summary");
    var parts = [summary];
    var files = el("p", "compare-files");
    files.appendChild(document.createTextNode("Before: "));
    files.appendChild(el("strong", "", names.before));
    files.appendChild(document.createTextNode(" · After: "));
    files.appendChild(el("strong", "", names.after));
    summary.appendChild(files);

    var total = result.sections[0].rows[0];   // the Resume Score total leads, like on the page
    var lead = el("div", "compare-lead");
    var change = total.changed ? total.change : "None";
    [["Score before", total.before, ""], ["Score after", total.after, ""],
     ["Change", change, directionClass(total)]].forEach(function (item) {
      var stat = el("p", "compare-stat");
      stat.appendChild(el("span", "compare-stat-label", item[0]));
      stat.appendChild(el("span", "compare-stat-value" + item[2], item[1]));
      lead.appendChild(stat);
    });
    summary.appendChild(lead);
    summary.appendChild(el("p", "compare-finding", result.finding));
    if (result.note) summary.appendChild(el("p", "compare-note", result.note));

    if (!result.unchanged) {
      var table = el("table", "compare-table");
      table.appendChild(el("caption", "sr-only", "Before and after, measured against " + result.career));
      var head = el("tr");
      [["", ""], ["Before", ""], ["After", ""], ["Change", "compare-change"]].forEach(function (pair) {
        var th = el("th", pair[1], pair[0]);
        if (!pair[0]) th.appendChild(el("span", "sr-only", "Measure"));
        th.scope = "col";
        head.appendChild(th);
      });
      var thead = el("thead");
      thead.appendChild(head);
      table.appendChild(thead);
      result.sections.forEach(function (section, index) {
        var body = el("tbody");
        // the score total is already the lead figures above, so the table starts at its breakdown
        var rows = index === 0 ? section.rows.slice(1) : section.rows;
        var groupRow = el("tr");
        var group = el("th", "compare-group", section.title);
        group.scope = "colgroup";
        group.colSpan = 4;
        groupRow.appendChild(group);
        body.appendChild(groupRow);
        rows.forEach(function (row) {
          var tr = el("tr");
          var label = el("th", "", row.label);
          label.scope = "row";
          tr.appendChild(label);
          tr.appendChild(compareCell("td", row.before, "", "Before"));
          tr.appendChild(compareCell("td", row.after, "", "After"));
          tr.appendChild(compareCell("td", row.change === "same" ? "Same" : row.change,
            "compare-change" + (row.changed ? "" : " is-same") + directionClass(row)));
          body.appendChild(tr);
        });
        table.appendChild(body);
      });
      parts.push(table);
    }
    box.replaceChildren.apply(box, parts);
  }

  function initCompare() {
    var button = $("#cp-compare-button");
    var input = $("#compare-file");
    var reportForm = $("[data-report-form]");
    if (!button || !input || !reportForm) return;
    var label = $("[data-button-label]", button);
    var errorBox = $("#cp-compare-error");
    var box = $("#cp-compare-result");

    button.addEventListener("click", function () { input.click(); });
    input.addEventListener("change", function () {
      var file = input.files && input.files[0];
      if (!file) return;
      input.value = "";   // choosing the same file again still triggers a new comparison
      var problem = checkFile(file);   // the same checks as the first upload; the server checks again
      errorBox.textContent = problem;
      if (problem) return;

      var data = new FormData();
      data.append("text", $("input[name=text]", reportForm).value);
      data.append("resume_file", file);
      button.disabled = true;
      button.classList.add("is-loading");
      label.textContent = "Comparing…";
      box.setAttribute("aria-busy", "true");

      fetch("/api/compare", { method: "POST", body: data })
        .then(jsonOrError)
        .then(function (result) {
          showComparison(result, box, { before: $("input[name=name]", reportForm).value || "Your resume", after: file.name });
          $("#cp-compare-status").textContent = "Comparison ready. " + result.finding;
          // the PDF now includes this comparison (the server works it out again from the text)
          $("[data-report-compare-text]", reportForm).value = result.after_text;
          $("[data-report-compare-name]", reportForm).value = file.name;
          label.textContent = "Compare another version";
          if (box.getBoundingClientRect().top > window.innerHeight * 0.6) {
            box.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
          }
        })
        .catch(function (error) {
          errorBox.textContent = error instanceof TypeError
            ? "Couldn't reach the server. Check your connection and try again." : error.message;
        })
        .finally(function () {
          button.disabled = false;
          button.classList.remove("is-loading");
          if (label.textContent === "Comparing…") label.textContent = "Choose the other version";
          box.removeAttribute("aria-busy");
        });
    });
  }

  /* ---------- 9. Download report: a normal form POST; show it's working for a moment ---------- */
  function initReport() {
    var form = $("[data-report-form]");
    if (!form) return;
    form.addEventListener("submit", function (event) {
      // Two buttons send this form: the one in the title bar and the one at the end of the report
      var button = event.submitter || $("[data-download]", form);
      var label = $("[data-button-label]", button);
      button.classList.add("is-loading");
      label.textContent = "Preparing PDF…";
      // The browser downloads the file and stays on this page, so restore the button
      setTimeout(function () {
        button.classList.remove("is-loading");
        label.textContent = "Download report";
      }, 2500);
    });
  }

  /* ---------- 8. Results bar: "Edit skills" opens the input card above the results ---------- */
  function initEditSkills() {
    var button = $("#edit-skills");
    var panel = $("#analyze-panel");
    if (!button || !panel) return;
    button.addEventListener("click", function () {
      var opening = panel.hidden;
      panel.hidden = !opening;
      button.setAttribute("aria-expanded", opening ? "true" : "false");
      if (opening) {
        selectTab($("#tab-text"), false);
        var textarea = $("#input_text");
        textarea.focus({ preventScroll: true });
        textarea.setSelectionRange(textarea.value.length, textarea.value.length);
        panel.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initTheme();
    initTabs();
    initDropzone();
    initForm();
    initMic();
    initSimulator();
    initJdMatch();
    initCompare();
    initEditSkills();
    initReport();
    initResults();
  });
})();
