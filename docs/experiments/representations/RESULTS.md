# Σύγκριση αναπαραστάσεων — seed 42

Μόνο validation. Accuracy στην εποχή μέγιστης macro-F1. Εποχές από 1.

| Αναπαράσταση | Αρχικοποίηση | Macro-F1 (%) | Accuracy (%) | Καλύτερη εποχή | Ολοκληρωμένες εποχές |
|---|---|---:|---:|---:|---:|
| xyz | scratch | 89.65 | 89.63 | 21 | 25 |
| xyz | ImageNet | 90.74 | 90.44 | 18 | 25 |
| motion | scratch | 85.95 | 86.00 | 12 | 19 |
| motion | ImageNet | 88.23 | 88.28 | 16 | 23 |
| fft | scratch | 72.09 | 71.48 | 10 | 17 |
| fft | ImageNet | 76.33 | 75.70 | 8 | 15 |

## Έλεγχος και όρια

Logs, contiguous finite histories, current input hashes, best/last checkpoint histories, provenance and finite model tensors verified.

- One seed for motion/FFT; no significance claim.
- Training metrics are accumulated during optimization, not a separate frozen-model evaluation.
- Recorded epoch times include pacing/cooling; not a fair computational-speed comparison.
- XYZ used an older code commit and worker/thread settings; core model and optimization logic are unchanged, but runs are not bitwise matched.
- Provenance hashes manifests and normalization, not every generated image; historical image contents cannot be independently proven from these hashes.
- Validation-selected checkpoints; locked test not evaluated.

## Συμπεριφορά εκπαίδευσης

| Εκτέλεση | Train accuracy στην επιλογή (%) | Τελική val F1 (%) | Val loss στην επιλογή / τελική | Λεπτά epochs |
|---|---:|---:|---:|---:|
| xyz_scratch_seed42 | 97.14 | 87.85 | 0.433 / 0.506 | 65.7 |
| xyz_imagenet_full_seed42 | 98.58 | 89.48 | 0.439 / 0.538 | 66.7 |
| motion_scratch_seed42 | 97.47 | 81.59 | 0.597 / 0.728 | 265.4 |
| motion_imagenet_full_seed42 | 98.92 | 86.23 | 0.565 / 0.645 | 217.8 |
| fft_scratch_seed42 | 91.03 | 67.60 | 1.128 / 1.528 | 168.6 |
| fft_imagenet_full_seed42 | 93.93 | 72.72 | 0.949 / 1.245 | 141.0 |

## Ερμηνεία

Όλες οι E5–E8 ολοκληρώθηκαν με το προκαθορισμένο early stopping: επτά εποχές χωρίς νέα μέγιστη macro-F1. Δεν απαιτούνταν συμπλήρωση 25 εποχών.

- xyz: όφελος ImageNet 1.09 ποσοστιαίες μονάδες macro-F1.
- motion: όφελος ImageNet 2.28 ποσοστιαίες μονάδες macro-F1.
- fft: όφελος ImageNet 4.23 ποσοστιαίες μονάδες macro-F1.

Στον ίδιο διαχωρισμό και seed η κατάταξη είναι XYZ > κίνηση > FFT και για τις δύο αρχικοποιήσεις. Η προεκπαίδευση βοηθά όλες τις αναπαραστάσεις, χωρίς να ανατρέπει αυτήν την κατάταξη.
Η υψηλή train accuracy και η αύξηση validation loss μετά την καλύτερη επιλογή είναι ενδείξεις υπερπροσαρμογής, εντονότερες στο FFT. Η χαμηλότερη validation loss δεν συμπίπτει αναγκαστικά με τη μέγιστη macro-F1: η επιλογή παραμένει βάσει του προκαθορισμένου κριτηρίου macro-F1.
Το FFT magnitude χάνει τη φάση, αλλά τα αποτελέσματα δεν απομονώνουν την αιτία της υστέρησής του. Δεν αποδεικνύουν ότι το FFT γενικά είναι κατώτερο ούτε αξιοπιστία σε webcam.
Η σύγκριση χρόνων δεν είναι ισότιμη λόγω διαφορετικού pacing και περιβάλλοντος εκτέλεσης. Δεν καταγράφηκαν cooling pauses στις τέσσερις νέες εκτελέσεις.

## Επόμενο βήμα

Πάγωμα γραπτού σχεδίου τελικής αξιολόγησης: XYZ/ImageNet πλήρους προσαρμογής ως κύρια ρύθμιση, με προκαθορισμένα checkpoints, συγκρίσεις και μετρικές πριν από οποιαδήποτε πρόσβαση στο κλειδωμένο test. Δεν ξεκίνησε νέα εκπαίδευση ή test evaluation.
