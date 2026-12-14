/* Reports browser-to-API requests. Background job progress comes from the job API. */
const RequestActivity = (() => {
  const strip = document.getElementById('request-activity');
  const summary = document.getElementById('request-summary');
  const target = document.getElementById('request-target');
  let pending = 0;
  let failures = 0;
  let timer;

  function render(state, message) {
    strip.dataset.state = state;
    summary.textContent = message;
    target.textContent = ConnectionManager.usesLaptop() ? 'Laptop API' : 'Cloud API';
  }

  function busy() {
    render('busy', pending === 1 ? '1 request in flight' : pending + ' requests in flight');
  }

  async function track(request) {
    if (!pending) {
      failures = 0;
      timer = setTimeout(busy, 180);
    }
    pending++;
    if (strip.dataset.state === 'busy') busy();
    try {
      return await request();
    } catch (error) {
      // A new search or a view change cancels the previous request deliberately.
      if (error?.name !== 'AbortError') failures++;
      throw error;
    } finally {
      pending--;
      if (!pending) {
        clearTimeout(timer);
        render(failures ? 'error' : 'complete', failures
          ? failures + (failures === 1 ? ' request failed' : ' requests failed')
          : 'Transfer complete');
      } else if (strip.dataset.state === 'busy') {
        busy();
      }
    }
  }

  return {track};
})();
