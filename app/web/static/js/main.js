// MedQuery — main.js

// Going back to a page can bring it back exactly as it was left: with the button still
// disabled and "Searching…". Load it fresh instead.
window.addEventListener('pageshow', function (e) {
    if (e.persisted) location.reload();
});

document.addEventListener('DOMContentLoaded', function () {

    // ── Auto-hide "it worked" messages after 5s ──
    // Only those: errors and warnings stay until closed, and notes that are part of a
    // page (e.g. "the LLM is not running") have no close button and always stay.
    setTimeout(function () {
        document.querySelectorAll('.alert-dismissible.alert-success, .alert-dismissible.alert-info').forEach(function (el) {
            el.style.transition = 'opacity 0.4s';
            el.style.opacity = '0';
            setTimeout(function () { if (el.parentNode) el.remove(); }, 400);
        });
    }, 5000);

    // ── Scroll-to-top button ──
    const scrollBtn = document.getElementById('scrollTopBtn');
    if (scrollBtn) {
        window.addEventListener('scroll', function () {
            scrollBtn.classList.toggle('visible', window.scrollY > 320);
        });
    }

    // ── Auto-resize textarea ──
    const textarea = document.getElementById('question');
    if (textarea) {
        textarea.addEventListener('input', function () {
            this.style.height = 'auto';
            this.style.height = this.scrollHeight + 'px';
        });
    }

    // ── Keyboard shortcut Ctrl+/ to focus search ──
    document.addEventListener('keydown', function (e) {
        if (e.ctrlKey && e.key === '/') {
            e.preventDefault();
            const q = document.getElementById('question');
            if (q) q.focus();
        }
    });

    // ── Stagger fade-up animation on result cards ──
    document.querySelectorAll('.fade-up').forEach(function (el, i) {
        el.style.animationDelay = (i * 0.07) + 's';
    });

    // ── Copy a passage ──
    // The text is read from the page. It must never be written into the button's onclick:
    // quotes in a document would end the attribute, and the rest could run as code.
    window.copyPassage = function (button) {
        const text = button.closest('.card').querySelector('.result-content').textContent;
        function done() {
            const orig = button.innerHTML;
            button.innerHTML = '<i class="fas fa-check me-1"></i>Copied';
            button.disabled = true;
            setTimeout(function () { button.innerHTML = orig; button.disabled = false; }, 2000);
        }
        function copyOldWay() {
            const ta = document.createElement('textarea');
            ta.value = text;
            document.body.appendChild(ta);
            ta.select();
            if (document.execCommand('copy')) done();
            ta.remove();
        }
        // Browsers offer navigator.clipboard only on https and localhost
        if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, copyOldWay);
        else copyOldWay();
    };

    // ── Bootstrap tooltips ──
    document.querySelectorAll('[title]').forEach(function (el) {
        if (window.bootstrap) new bootstrap.Tooltip(el);     // not loaded when offline
    });
});