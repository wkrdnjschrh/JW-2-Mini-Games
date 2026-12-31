const CACHE_NAME = 'jw2-mini-games-v14.11';
const ASSETS = [
  './',
  './index.html',
  './manifest.json',
  './icon-192.png',
  './icon-512.png',
  './assets/da_pittsburgh.webp',
  './assets/da_hawaii.webp',
  './assets/da_japan.webp',
  './assets/da_west.webp'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) =>
      Promise.all(
        ASSETS.map((url) =>
          fetch(new Request(url, { cache: 'reload' }))
            .then((res) => (res && res.status === 200 ? cache.put(url, res) : null))
            .catch(() => null)
        )
      )
    )
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;

  event.respondWith(
    caches.match(event.request).then((cached) => {
      const fallbackPromise = cached
        ? Promise.resolve(cached)
        : (event.request.mode === 'navigate' ? caches.match('./index.html') : Promise.resolve(null));

      const netUpdate = fetch(event.request, { cache: 'no-store' })
        .then((response) => {
          if (response && response.status === 200) {
            const clone = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
          }
          return response;
        })
        .catch(() => null);

      return fallbackPromise.then((hit) => {
        if (hit) {
          event.waitUntil(netUpdate);
          return hit;
        }
        return netUpdate.then((res) => res || caches.match('./index.html'));
      });
    })
  );
});
