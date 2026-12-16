# Knowledge

Put the documents the chatbot answers from in this folder: a resume (`.pdf`), a bio or notes (`.md`, `.txt`).
Everything here except this README is git-ignored: the documents never go into the repository or the Docker image
(docker compose mounts this folder read-only into the container).

The service indexes them at startup and again within a few seconds whenever a file here is added, changed or
removed. To index right away: `curl -X POST -H "Authorization: Bearer $API_KEY" localhost:8095/v1/reindex`.

Tips:
- Write facts plainly, in full sentences, under headings (`## Experience`, `## Hobbies`; in a PDF resume, headings
  in capitals such as `EXPERIENCE`): each section becomes its own passages, and the heading travels with them.
- In a resume, put each role's dates at the end of its title line ("Software Engineer, Payments  Summer 2021") and
  the company on the line above it: each role then becomes its own passage, labelled with company and role, so a
  question about one employer finds all of its roles.
- Scanned PDFs (images of text) have no text to extract: export the resume from its source instead.
- Only what's here can be answered. Anything you wouldn't want a stranger to read doesn't belong here.
