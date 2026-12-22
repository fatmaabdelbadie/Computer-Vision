# Computer Vision Projects (CSE381)

| Tier | # | Project | Result |
|---|---|---|---|
| 1 | 01 | [Document & ID Scanner](01-document-scanner) | A4 aspect ratio within 0.9 % |
| 1 | 02 | [N-Image Panorama Stitcher](02-panorama-stitcher) | Shuffled order recovered 5/5 |
| 1 | 03 | [Bubble-Sheet Exam Grader](03-bubble-sheet-grader) | 480/480 answers correct |
| 2 | 04 | [Smart Parking Occupancy](04-parking-occupancy) | 99.45 % per-bay accuracy |
| 2 | 05 | [HDR Fusion with Ghost Removal](05-hdr-fusion) | 12.4 stops, 0.034-stop error |
| 2 | 06 | [ISP Playground](06-isp-playground) | WB error 17.8° → 0.44° |
| 2 | 07 | [AR Museum & Campus Guide](07-ar-campus-guide) | 2.3 cm / 1.7° pose error |
| 3 | 08 | [Leaf Disease Classifier + Campus Health Map](08-leaf-health) | 84.3 % (classical 63.7 %), campus scan |
| 3 | 09 | [Arabic Handwritten Character & Word Reader](09-arabic-handwriting) | 91.2 % letters, 99.6 % words |
| 3 | 10 | [Chest X-ray Pneumonia Screening](10-chest-xray-screening) | AUC 0.977, 97.9 % sensitivity |

## Run
```bash
git clone https://github.com/fatmaabdelbadie/Computer-Vision
cd Computer-Vision/<project>
pip install -r requirements.txt
python main.py
```
