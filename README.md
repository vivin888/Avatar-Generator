# Avatar-Generator-FYP — Active Hybrid Pipeline

Multilingual Sign Language Video-to-HamNoSys/SiGML Avatar Generation Pipeline (Final Year Project).

## Repository Branch Workflow (For Team Members)

This repository uses feature branches off `main` so each team member can upload their module cleanly and merge via Pull Requests:

- `main` — Shared project base & merged integration branch
- `palm-orientation` — Palm Orientation module (Single-Tag v15 + Continuous Multi-Tag v10–v13, 3D geometry, manifests & evaluation reports)

### How to Upload Your Module Branch & Merge

```bash
# 1. Clone the repository
git clone https://github.com/vivin888/Avatar-Generator-FYP--Active_Hybrid_Pipeline.git
cd Avatar-Generator-FYP--Active_Hybrid_Pipeline

# 2. Create a new branch from main for your module (e.g., handshape, location, movement)
git checkout main
git pull origin main
git checkout -b <your-module-branch-name>

# 3. Put your code inside a clean module folder (no training/testing videos or >100 MB weights)
git add .
git commit -m "Add <module> implementation"
git push -u origin <your-module-branch-name>
```

Then open a **Pull Request** on GitHub from your branch into `main` to review and merge everything together.
