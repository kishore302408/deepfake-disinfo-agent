# Abstract & Presentation Outline (8–9 Slides)

1. **Title, Team & Track**: Proactive Deepfake & Disinformation Agent — CyberPeace ISR Hackathon, Problem 1: Agentic AI Tools.
2. **Problem Statement**: Synthetic media and recycled archival photos spread across social, messaging, and video platforms long before human moderators receive user reports, overwhelming review queues.
3. **Solution Overview**: Autonomous multi-modal agent watching streaming feeds, running 8 forensic tools, detecting coordinated bursts, ranking review priority (`confidence × harm × spread`), and explaining every decision.
4. **Worked Example (`post_018`)**: Real 2019 flood photo reposted with a 2027 dam-collapse caption — image classifier alone says `real`, but perceptual hash + cross-modal + fact-check retrieval resolve the conflict as `misleading_context`.
5. **Tool Chain & Conflict Resolution**: Metadata, perceptual hashing, ELA+FFT image ensemble, video face-ROI temporal checks, voice-spoof forensics, EN/HI/TA claim retrieval, cross-modal checks, and burst coordination — plus explicit `"uncertain"` abstain path.
6. **Prioritisation & Reviewer Explainability**: Live Streamlit dashboard showing ranked review queue, media players + transcripts, "Show Your Work" tool trace, cross-platform spread timeline, and Accept/Override human feedback loop.
7. **Evaluation, Hard Negatives & Unseen Fakes**: `97.73%` exact accuracy (`1.000` harmful F1, `0.0%` false-alarm rate across 7 hard negatives) on `feed.json`; `87.5%` exact accuracy on unseen `fresh_feed.json`; honest unseen-generator drop reported (`1.00 -> 0.00` standalone detector, `0.50` recovered + `2` abstained via agent).
8. **Responsible Design & Limitations**: 100% synthetic sandbox media, human-in-the-loop review, abstain-first calibration (`ECE=0.0988`), documented limitations and licences.
9. **Team Feasibility & Originality**: Modular 4-field contract architecture, offline demo resilience, cross-modal conflict resolution, Indian-language (Hindi & Tamil) claim retrieval, and cross-platform coordination timelines.
