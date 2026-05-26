"""
Run this on one cropped Part-D sheet to visualise where every section box
falls.  Open the output image and read off the correct coordinates from it.

Usage:
    python debug_sections.py output/cropped/part-d/img_0001.jpg
"""
import cv2, sys, os

TARGET_SIZE = (600, 1500)

SECTIONS_HANDWRITTEN = {
    "registration_no":     (20,  222, 460, 280),   # "2578U00582" — top box, no centre code
    "roll_no_written":     (20,  298, 405, 368),   # "7800582" — left column only
    "course_code_written": (132, 843, 396, 905),   # "UI2005" — handwritten row only
}
# Distinct colours per section so they are easy to tell apart
COLORS = [(0,200,0), (0,100,255), (255,0,200)]

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "output/cropped/part-d/img_0001.jpg"
    img = cv2.imread(path)
    if img is None:
        print(f"Cannot read {path}"); return

    h, w = img.shape[:2]
    if (w, h) != TARGET_SIZE:
        img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    for (name, (x1,y1,x2,y2)), colour in zip(SECTIONS_HANDWRITTEN.items(), COLORS):
        cv2.rectangle(img, (x1,y1), (x2,y2), colour, 2)
        cv2.putText(img, name, (x1+4, y1+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)

    out = "debug_sections_overlay.jpg"
    cv2.imwrite(out, img)
    print(f"Saved: {out}  — open it and read off the correct (x1,y1,x2,y2) for each box")

if __name__ == "__main__":
    main()