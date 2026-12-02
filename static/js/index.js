// Section menu: scroll to a section on click, and mark the section in view.
document.addEventListener('DOMContentLoaded', function () {
  var nav = document.getElementById('toc-nav');
  var links = Array.prototype.slice.call(document.querySelectorAll('#toc-nav .toc-link'));
  if (!nav || !links.length) return;

  function target(link) {
    var id = link.getAttribute('href').slice(1);
    return id ? document.getElementById(id) : null;
  }

  links.forEach(function (link) {
    link.addEventListener('click', function (e) {
      e.preventDefault();
      var el = target(link);
      var top = el ? el.getBoundingClientRect().top + window.pageYOffset - nav.offsetHeight - 12 : 0;
      window.scrollTo({ top: top, behavior: 'smooth' });
    });
  });

  function mark() {
    var line = window.pageYOffset + nav.offsetHeight + 100;
    var current = links[0];
    links.forEach(function (link) {
      var el = target(link);
      if (el && el.getBoundingClientRect().top + window.pageYOffset <= line) current = link;
    });
    links.forEach(function (link) {
      link.classList.toggle('active', link === current);
    });
    // keep the marked link visible when the menu scrolls sideways on phones
    var menu = nav.querySelector('.toc-menu');
    if (menu && menu.scrollWidth > menu.clientWidth) {
      menu.scrollLeft = current.parentNode.offsetLeft - (menu.clientWidth - current.parentNode.offsetWidth) / 2;
    }
  }

  window.addEventListener('scroll', mark, { passive: true });
  mark();
});

// Looping clips start when they come into view.
document.addEventListener('DOMContentLoaded', function () {
  var videos = document.querySelectorAll('video.autoplay-video');
  if (!videos.length || !('IntersectionObserver' in window)) return;
  var observer = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (!entry.isIntersecting) return;
      entry.target.muted = true;
      entry.target.play().catch(function () {});
    });
  }, { rootMargin: '50px', threshold: 0.1 });
  Array.prototype.forEach.call(videos, function (v) { observer.observe(v); });
});
