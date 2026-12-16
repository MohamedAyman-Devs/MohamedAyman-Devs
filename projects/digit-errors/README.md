# Where does a digit classifier go wrong?

An RBF support vector machine correctly classified 357 of 360 held-out images. Two handwritten eights looked like ones to the model. It read one nine as a seven.

![Two eights classified as ones and a nine classified as a seven](errors.png)

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Most frequent training label | 10.00% | 0.0182 |
| RBF SVM | 99.17% | 0.9916 |

## Reproduce the experiment

Run in a fresh Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest
```

The script uses the [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) bundled with the package. A stratified split with seed 42 reserves 20% of 1,797 images for testing. Both models see the same training examples. Each input contains 64 raw pixel intensities.

Read the printed confusion matrix by row for the true digit and by column for the prediction. Macro F1 gives each digit equal weight. This single split measures performance on small, preprocessed images. Performance on phone photos or unseen writers remains untested.
