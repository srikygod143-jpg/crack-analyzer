from flask import Flask, request, render_template
import cv2
import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def analyze(ref_img, test_img, index):
    ref = cv2.resize(ref_img, (256, 256))
    test = cv2.resize(test_img, (256, 256))

    ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

    ref_gray = cv2.GaussianBlur(ref_gray, (5, 5), 0)
    test_gray = cv2.GaussianBlur(test_gray, (5, 5), 0)

    ref_edges = cv2.Canny(ref_gray, 40, 140)
    test_edges = cv2.Canny(test_gray, 40, 140)

    kernel = np.ones((3, 3), np.uint8)

    ref_edges = cv2.dilate(ref_edges, kernel, iterations=1)
    test_edges = cv2.dilate(test_edges, kernel, iterations=1)

    diff = cv2.absdiff(ref_edges, test_edges)

    _, diff = cv2.threshold(diff, 50, 255, cv2.THRESH_BINARY)
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, kernel)

    crack_pixels = np.count_nonzero(diff)
    total_pixels = diff.shape[0] * diff.shape[1]

    raw_score = crack_pixels / total_pixels

    damage_score = min(raw_score * 7.5, 1.0)
    damage_percent = round(damage_score * 100, 1)

    if damage_percent > 60:
        severity = "Severe"
        report = "Severe structural damage detected. Multiple crack regions identified."
        recommendation = "⚠ Immediate repair required."
    elif damage_percent > 25:
        severity = "Moderate"
        report = "Moderate cracks detected. Surface deterioration present."
        recommendation = "⚠ Repair recommended."
    else:
        severity = "Minor"
        report = "Minor cracks detected. No immediate structural risk."
        recommendation = "✔ Monitor regularly."

    dip_method = "Gaussian Smoothing → Canny Edge Detection → Morphological Filtering → Image Differencing"

    overlay = test.copy()
    overlay[diff > 0] = [0, 0, 255]

    overlay_path = os.path.join(UPLOAD_FOLDER, f"overlay_{index}.jpg")
    diff_path = os.path.join(UPLOAD_FOLDER, f"diff_{index}.jpg")

    cv2.imwrite(overlay_path, overlay)
    cv2.imwrite(diff_path, diff)

    return {
        "overlay": overlay_path,
        "diff": diff_path,
        "damage": damage_percent,
        "severity": severity,
        "report": report,
        "recommendation": recommendation,
        "dip": dip_method
    }


@app.route('/', methods=['GET', 'POST'])
def home():
    results = []
    ref_img_path = None

    if request.method == 'POST':
        ref_file = request.files.get('ref_image')
        test_files = request.files.getlist('test_image')

        if ref_file and len(test_files) > 0:
            ref_path = os.path.join(UPLOAD_FOLDER, "ref.jpg")
            ref_file.save(ref_path)
            ref_img = cv2.imread(ref_path)

            ref_img_path = ref_path

            for i, file in enumerate(test_files):
                if file.filename == "":
                    continue

                test_path = os.path.join(UPLOAD_FOLDER, f"test_{i}.jpg")
                file.save(test_path)

                test_img = cv2.imread(test_path)

                result = analyze(ref_img, test_img, i)
                results.append(result)

    return render_template(
        'index.html',
        results=results,
        ref_img=ref_img_path
    )


# ✅ RENDER COMPATIBLE RUN
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)