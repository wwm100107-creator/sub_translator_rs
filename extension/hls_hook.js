(() => {
  "use strict";

  if (window.__subTranslatorHlsHooked) {
    return;
  }
  window.__subTranslatorHlsHooked = true;

  const postedUrls = new Set();

  function extractUrlString(input) {
    try {
      if (typeof input === "string") {
        return input;
      }
      if (input && typeof input === "object") {
        if (typeof input.url === "string") {
          return input.url;
        }
        if (input instanceof URL) {
          return input.href;
        }
        if (typeof input.href === "string") {
          return input.href;
        }
      }
    } catch (_) {
      return null;
    }
    return null;
  }

  function resolveM3u8Url(raw) {
    if (!raw || typeof raw !== "string") {
      return null;
    }
    const trimmed = raw.trim();
    if (!trimmed || trimmed.startsWith("data:") || trimmed.startsWith("blob:")) {
      return null;
    }
    try {
      const base = typeof location !== "undefined" && location.href ? location.href : undefined;
      const parsed = base ? new URL(trimmed, base) : new URL(trimmed);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        return null;
      }
      const lowerPath = parsed.pathname.toLowerCase();
      const lowerFull = parsed.href.toLowerCase();
      if (
        lowerPath.endsWith(".m3u8") ||
        lowerPath.includes(".m3u8/") ||
        /\.m3u8(\?|#|$)/i.test(lowerFull)
      ) {
        return parsed.href;
      }
    } catch (_) {
      return null;
    }
    return null;
  }

  function notifyHlsUrl(raw) {
    try {
      const resolved = resolveM3u8Url(raw);
      if (!resolved || postedUrls.has(resolved)) {
        return;
      }
      if (postedUrls.size > 128) {
        postedUrls.clear();
      }
      postedUrls.add(resolved);
      window.postMessage(
        {
          source: "sub-translator-hls",
          url: resolved,
          timestamp: Date.now()
        },
        "*"
      );
    } catch (_) {
      // Never interfere with host page execution
    }
  }

  try {
    if (typeof window.fetch === "function") {
      const origFetch = window.fetch;
      window.fetch = function subTranslatorFetch(input, init) {
        try {
          notifyHlsUrl(extractUrlString(input));
        } catch (_) {
          // Ignore hook inspection errors
        }
        return origFetch.apply(this, arguments);
      };
    }
  } catch (_) {
    // Ignore if window.fetch is non-configurable
  }

  try {
    if (typeof XMLHttpRequest !== "undefined" && XMLHttpRequest.prototype && XMLHttpRequest.prototype.open) {
      const origOpen = XMLHttpRequest.prototype.open;
      XMLHttpRequest.prototype.open = function subTranslatorXhrOpen(method, url) {
        try {
          notifyHlsUrl(extractUrlString(url));
        } catch (_) {
          // Ignore hook inspection errors
        }
        return origOpen.apply(this, arguments);
      };
    }
  } catch (_) {
    // Ignore if XHR.prototype.open is non-configurable
  }
})();
