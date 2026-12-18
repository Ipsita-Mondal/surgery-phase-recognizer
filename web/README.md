# Web app

Next.js (App Router) dashboard for the surgery phase recognizer: overview, model comparison,
a scrubbable per-video demo, and an about page.

```bash
npm install
npm run dev     # http://localhost:3000
npm run build
```

Data comes from `src/data/report.json`, produced by `../ml/scripts/export_web.py`. The checked-in
report is generated from synthetic data and is flagged as such in the UI.
