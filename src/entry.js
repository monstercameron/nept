if (new URLSearchParams(location.search).has('range')) {
  import('./range/main.js');
} else {
  import('./main.js');
}
