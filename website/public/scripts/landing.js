(function () {
  "use strict";
  var reduceMq = window.matchMedia("(prefers-reduced-motion: reduce)");
  var reduce = reduceMq.matches;
  reduceMq.addEventListener("change", function () {
    reduce = reduceMq.matches;
    if (reduce) document.querySelectorAll(".reveal").forEach(function (el) { el.classList.add("is-in"); });
  });

  var seen = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (!entry.isIntersecting) return;
      entry.target.classList.add("is-in");
      seen.unobserve(entry.target);
    });
  }, { threshold: 0.2 });
  document.querySelectorAll(".section, .mini-galaxy").forEach(function (el) {
    el.classList.add("reveal");
    if (reduce) el.classList.add("is-in");
    else seen.observe(el);
  });

  var stories = {
    outage: {
      q: "Why did the API go down?",
      nodes: ["outage", "jwt", "review", "limit"],
      edges: ["jwt-outage", "review-jwt", "review-limit"],
      text: "The query “Why did the API go down?” shares no words with JWT expiry or Alice’s review. Activation starts at the API outage, crosses CAUSED_BY to JWT expiry, then SUGGESTED_BY to Alice’s review, which also suggested rate limiting."
    },
    review: {
      q: "What did the review change?",
      nodes: ["review", "jwt", "limit"],
      edges: ["review-jwt", "review-limit"],
      text: "Alice’s review connects to JWT expiry (SUGGESTED_BY) and to rate limiting. Those memories do not contain the words “review change”."
    },
    redis: {
      q: "redis cache",
      nodes: ["redis"],
      edges: [],
      text: "Only the Redis note shares those words. It has no synapse to the outage, so activation stops."
    }
  };
  var graph = document.querySelector(".recall-graph");
  var live = document.getElementById("recall-live");
  var input = document.getElementById("recall-q");
  function paint(key) {
    var story = stories[key] || stories.outage;
    input.value = story.q;
    live.textContent = story.text;
    document.querySelectorAll("[data-story]").forEach(function (row) {
      row.classList.toggle("is-current", row.getAttribute("data-story") === key);
    });
    document.querySelectorAll("#demo-recall [data-preset]").forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-preset") === key ? "true" : "false");
    });
    graph.classList.remove("is-playing");
    graph.querySelectorAll(".node, .edge").forEach(function (el) { el.classList.remove("is-hot"); });
    if (reduce) {
      story.nodes.forEach(function (id) {
        var node = graph.querySelector('[data-node="' + id + '"]');
        if (node) node.classList.add("is-hot");
      });
      story.edges.forEach(function (id) {
        var edge = graph.querySelector('[data-edge="' + id + '"]');
        if (edge) edge.classList.add("is-hot");
      });
      return;
    }
    graph.classList.add("is-playing");
    story.nodes.forEach(function (id, i) {
      setTimeout(function () {
        var node = graph.querySelector('[data-node="' + id + '"]');
        if (node) node.classList.add("is-hot");
        var edge = story.edges[i - 1];
        if (edge) {
          var line = graph.querySelector('[data-edge="' + edge + '"]');
          if (line) line.classList.add("is-hot");
        }
      }, i * 280);
    });
  }
  document.querySelectorAll("#demo-recall [data-preset]").forEach(function (btn) {
    btn.addEventListener("click", function () { paint(btn.getAttribute("data-preset")); });
  });
  document.getElementById("recall-run").addEventListener("click", function () {
    var q = input.value.toLowerCase();
    if (q.indexOf("redis") >= 0) paint("redis");
    else if (q.indexOf("review") >= 0) paint("review");
    else paint("outage");
  });
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter") document.getElementById("recall-run").click();
  });
  paint("outage");

  var memories = {
    limit: {
      line: "Alice suggested rate limiting after the JWT expiry outage.",
      type: "decision",
      tags: "alice, auth, incident",
      links: "review — SUGGESTED → rate limiting · JWT expiry — CAUSED_BY → API outage"
    },
    ttl: {
      line: "We will keep tokens valid for 15 minutes.",
      type: "fact",
      tags: "auth, jwt",
      links: "token lifetime — ABOUT → JWT expiry"
    }
  };
  var line = document.getElementById("remember-line");
  var chips = document.querySelectorAll("#remember-detect li");
  function remember(key) {
    var mem = memories[key];
    document.querySelectorAll("#demo-remember [data-memory]").forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-memory") === key ? "true" : "false");
    });
    document.getElementById("remember-type").textContent = mem.type;
    document.getElementById("remember-tags").textContent = mem.tags;
    document.getElementById("remember-links").textContent = mem.links;
    if (reduce) { line.textContent = mem.line; return; }
    line.textContent = "";
    var i = 0;
    (function type() {
      if (i <= mem.line.length) {
        line.textContent = mem.line.slice(0, i);
        i += 1;
        setTimeout(type, 18);
      }
    })();
  }
  document.querySelectorAll("#demo-remember [data-memory]").forEach(function (btn) {
    btn.addEventListener("click", function () { remember(btn.getAttribute("data-memory")); });
  });
  chips.forEach(function (chip) { chip.style.opacity = "1"; });

  var recap = document.getElementById("recap");
  var recapFull = recap.textContent;
  function playRecap() {
    if (reduce) { recap.textContent = recapFull; return; }
    var lines = recapFull.trim().split("\n");
    recap.textContent = "";
    lines.forEach(function (row, i) {
      setTimeout(function () {
        recap.textContent += (i ? "\n" : "") + row;
      }, i * 220);
    });
  }
  document.getElementById("recap-replay").addEventListener("click", playRecap);

  var lifeOrder = ["remember", "encode", "recall", "reinforce", "decay"];
  var lifeIndex = 0;
  var lifeTimer = 0;
  var lifePaused = false;
  function lifeShow(id) {
    lifeIndex = lifeOrder.indexOf(id);
    lifeOrder.forEach(function (key) {
      var tab = document.getElementById("life-tab-" + key);
      var panel = document.getElementById("life-" + key);
      var on = key === id;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
      panel.hidden = !on;
      var dot = document.querySelector('[data-station="' + key + '"]');
      if (dot) dot.classList.toggle("is-on", on);
    });
  }
  function lifeArm() {
    clearInterval(lifeTimer);
    if (reduce || lifePaused) return;
    lifeTimer = setInterval(function () {
      lifeShow(lifeOrder[(lifeIndex + 1) % lifeOrder.length]);
    }, 2400);
  }
  document.querySelectorAll(".life-steps button").forEach(function (btn, i) {
    btn.addEventListener("click", function () {
      lifeShow(lifeOrder[i]);
      lifePaused = true;
      document.getElementById("life-pause").setAttribute("aria-pressed", "true");
      document.getElementById("life-pause").textContent = "Play";
      lifeArm();
    });
    btn.addEventListener("keydown", function (e) {
      var next = i;
      if (e.key === "ArrowRight") next = (i + 1) % lifeOrder.length;
      else if (e.key === "ArrowLeft") next = (i - 1 + lifeOrder.length) % lifeOrder.length;
      else return;
      e.preventDefault();
      document.querySelectorAll(".life-steps button")[next].focus();
      lifeShow(lifeOrder[next]);
    });
  });
  document.getElementById("life-pause").addEventListener("click", function () {
    lifePaused = !lifePaused;
    this.setAttribute("aria-pressed", lifePaused ? "true" : "false");
    this.textContent = lifePaused ? "Play" : "Pause";
    lifeArm();
  });
  lifeShow("remember");
  lifeArm();

  var dock = document.getElementById("pro-dock");
  var tools = document.getElementById("tools");
  var footer = document.querySelector(".site-footer");
  if (dock && tools && !sessionStorage.getItem("nm-dock-dismiss")) {
    var placeDock = function () {
      var past = tools.getBoundingClientRect().bottom < 80;
      var footIn = footer && footer.getBoundingClientRect().top < window.innerHeight - 4;
      dock.hidden = !past || footIn;
    };
    placeDock();
    window.addEventListener("scroll", placeDock, { passive: true });
    document.getElementById("pro-dock-dismiss").addEventListener("click", function () {
      dock.hidden = true;
      sessionStorage.setItem("nm-dock-dismiss", "1");
      window.removeEventListener("scroll", placeDock);
    });
  }
})();
