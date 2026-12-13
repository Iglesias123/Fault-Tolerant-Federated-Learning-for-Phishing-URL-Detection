Phishing Websites, R. Mohammad and L. McCluskey, UCI Machine Learning Repository (id 327),
https://doi.org/10.24432/C51W2X, license CC BY 4.0. 11,055 rows, 30 features, Result: -1 phishing, 1 legitimate.
This copy was taken from a public GitHub mirror (npapernot/phishing-detection), checked against a second mirror
and against the published row count; header names were added. UCI itself could not be reached from the build
environment: download "Training Dataset.arff" from UCI once and compare before you submit.

Verification: python src/verify_dataset.py   (downloads the UCI zip) or
              python src/verify_dataset.py --arff "Training Dataset.arff"
It compares row count, label counts and every cell with this CSV and writes data/uci_verification.json.
