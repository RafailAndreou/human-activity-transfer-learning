# Παγωμένο πρωτόκολλο τελικής αξιολόγησης — v1

Καταγραφή: 12/09/2026, 22:19 Asia/Nicosia (UTC+03:00).
Κατάσταση: **FROZEN — TEST NOT EVALUATED**.
Αφετηρία κώδικα: `c02959ca963bdc470b02330f346dd94e37cedc07`.
Το Git commit που προσθέτει αυτό το αρχείο αποτελεί το σημείο παγώματος.
Δεν εκτελέστηκε inference ή υπολογισμός μετρικών στο test κατά τη σύνταξη.
Υπολογίστηκε μόνο SHA-256 του ήδη υπάρχοντος test manifest για ταυτοποίηση.
Προηγούμενη παραγωγή/δομική επαλήθευση εικόνων test δεν αποτελεί αξιολόγηση μοντέλου.

## 1. Επιλογή αποκλειστικά από validation

Κύρια ρύθμιση: **XYZ → ResNet-18, ImageNet, πλήρης προσαρμογή**.
Τα αποτελέσματα validation στηρίζουν αυτήν την επιλογή: μέση macro-F1
90,99% ± 0,26 π.μ. σε τρεις seeds, έναντι 89,06% ± 0,94 για XYZ scratch.
Στο seed 42, XYZ/ImageNet 90,74%, motion/ImageNet 88,23%, FFT/ImageNet 76,33%.
Πηγές: `xyz_three_seeds/summary.json`, `xyz_strategies/summary.json`,
`representations/summary.json`. Οι τελευταίες συγκρίσεις είναι μίας seed.

Παγώνουν **τέσσερις** αξιολογήσεις, μία ανά checkpoint, με κοινό seed 42.
Το 42 είναι η κοινή αρχική seed των συγκρίσεων, όχι επιλογή της καλύτερης seed.
Δεν επιλέγεται το seed 43 επειδή έχει την υψηλότερη XYZ validation επίδοση.
Δεν γίνεται ensemble ή μέσος όρος προβλέψεων.

| Σειρά | Εκτέλεση | Εποχή best (από 1) | Ρόλος |
|---|---|---:|---|
| 1 | xyz_imagenet_full_seed42 | 18 | Κύριο επιλεγμένο μοντέλο |
| 2 | xyz_scratch_seed42 | 21 | Έλεγχος επίδρασης ImageNet με ίδια αναπαράσταση/seed |
| 3 | motion_imagenet_full_seed42 | 16 | Σύγκριση θέσης–κίνησης με κοινή αρχικοποίηση/προσαρμογή |
| 4 | fft_imagenet_full_seed42 | 8 | Σύγκριση θέσης–φάσματος με κοινή αρχικοποίηση/προσαρμογή |

Κάθε διαδρομή είναι `code/training/checkpoints/<εκτέλεση>/best.pt`.
Η εποχή επιλέχθηκε με μέγιστη validation macro-F1, όχι ελάχιστη loss,
μέγιστη accuracy ή τελευταία εποχή. Σε ισοπαλία διατηρείται η πρώτη μέγιστη,
όπως στον υπάρχοντα trainer.

### Ακριβή SHA-256 checkpoints

```text
xyz_imagenet_full_seed42/best.pt
3edef98ef50e078527f0476fc26fcb4ab5ed94ed0f39868167332e61c8a129c2
xyz_scratch_seed42/best.pt
5b4fe6b028721d19dcf8e909f9aaf3fe1b74a3b82ce4a0ed81948b692811b6c8
motion_imagenet_full_seed42/best.pt
88675da70d1e40be2c42335efb11ec292e9b8b2f10c6a4b8cd1f2777506b3075
fft_imagenet_full_seed42/best.pt
5190ae3d30055514c4fbbcf50a85163b29f99a8c99219c1167761c63abf89e7f
```

Δεν αξιολογούνται motion/FFT scratch, XYZ head/partial, seeds 43/44 ή H0.
Παραμένουν έγκυρες **validation** συγκρίσεις. Οι επιπλέον δοκιμές δεν είναι
αναγκαίες για την κύρια test σύγκριση μεταφοράς γνώσης και την ελεγχόμενη
σύγκριση αναπαραστάσεων. Δεν θα διατυπωθεί test συμπέρασμα για την επίδραση
ImageNet μέσα σε motion/FFT ή για head/partial. Δεν προστίθενται πειράματα.

## 2. Αμετάβλητα δεδομένα και inference

Χρησιμοποιείται ο υπάρχων custom recording-disjoint διαχωρισμός, όχι official
cross-subject/cross-view. Αναμένονται 3.219 clips / 54 καταγραφές σύμφωνα με
την ήδη καταγεγραμμένη απογραφή. Όλα τα test clips αξιολογούνται, χωρίς
φιλτράρισμα δύσκολων κλάσεων, καμερών ή δειγμάτων. Ασυμφωνία πλήθους ή hashes
σταματά την εκτέλεση· δεν διορθώνεται με σιωπηρό αποκλεισμό.

SHA-256 αρχείων στο `code/training/manifests/`:

```text
train.csv: 4d35bee49a67ffeb82dceb5a04d678c9582949bfb36d7eb34124c6d0d913647a
validation.csv: e07b6d95af86b19feea8a1346e2c32690f70ddabb50e2a405141d74cf9110dde
test.csv: 69dbed41f122a081ce1275ca4a993dc4b8a1d457a54aa5f8c67a4a5a177cf81b
normalization.json: 05d7e154449cd30e886e6dcc4397fba2e2e26b3b3de6856cf2a16296392812a3
normalization_motion.json: 25ec6ea0cfa4c895e1863a3ebf29d94a195967fdd2929b03077993a5db41d212
normalization_fft.json: 993829e2275f59ea2e143d718f258fd97b7b774bac676a83daa3a0d7ae21112a
```

`code/training/config.yaml` SHA-256:
`dea1f40b5ab4aee01d439c731222d5b7f9ee38fd9c1e4d01fe8622ab2af7a997`.

Διατηρούνται οι ήδη παραχθείσες αναπαραστάσεις, normalization από train,
RGB 224×224, ImageNet mean/std και η υπάρχουσα αντιστοίχιση 51 κλάσεων (0–50).
Δεν επανεκτιμάται normalization ούτε εκπαιδεύεται μοντέλο σε train+validation.
Χρήση `model.eval()`, χωρίς gradients, augmentation ή test-time adaptation.
Μία πρόβλεψη ανά clip, argmax για top-1, χωρίς confidence threshold/abstention,
χωρίς smoothing ή webcam heuristics.

Εκτέλεση διαδοχικά σε ορατό terminal, CUDA, batch size 8, workers 0,
ένα CPU thread, καθυστέρηση 0,15 s ανά batch και GPU pause στους 75°C μέχρι
65°C. Αυτά αφορούν ασφάλεια εκτέλεσης, όχι επιλογή μοντέλου ή speed benchmark.

## 3. Μετρικές και παραδοτέα

Για **καθένα από τα τέσσερα** μοντέλα:

- Κύρια μετρική: macro-F1, μη σταθμισμένος μέσος στις 51 κλάσεις, zero_division=0.
- Δευτερεύουσες: top-1 accuracy, top-5 accuracy, weighted-F1 και balanced accuracy
  (μέσο recall των κλάσεων με πραγματική υποστήριξη).
- Ανά κλάση: precision, recall, F1 και support, με όλες τις κλάσεις 0–50.
- Ανά κάμερα L/M/R: πλήθος, accuracy, macro-F1, weighted-F1, balanced accuracy.
  Macro-F1 ανά κάμερα στις κλάσεις με support, με αναφορά των διαθέσιμων κλάσεων·
  δεν ερμηνεύεται ως ανεξάρτητο πείραμα cross-view.
- Αποθήκευση logits, sample ID, camera, truth, argmax και confidence ώστε όλα
  τα παράγωγα να επανυπολογίζονται χωρίς νέο inference.
- Confusion matrix 51×51 σε counts και row-normalized μορφή· PNG ανά μοντέλο.

Συγκεντρωτικά: ένας πίνακας όλων των συνολικών μετρικών και ένα γράφημα
macro-F1/top-1 για τα τέσσερα checkpoints, χωρίς error bars μίας εκτέλεσης.
Στο κύριο κείμενο εντάσσεται η confusion matrix του κύριου μοντέλου· οι άλλες
τρεις και τα πλήρη per-class/per-camera δεδομένα στο παράρτημα/αναφορές.
Για περιγραφική ανάλυση λαθών του κύριου μοντέλου: πέντε μεγαλύτερα off-diagonal
counts, ισοπαλία με αύξουσα true και predicted class index. Δεν χρησιμοποιούνται
για αλλαγή μοντέλου. Οι learning curves παραμένουν από train/validation, όχι test.
Δεν προστίθενται p-values, confidence intervals, calibration ή speed claims.

Ξεχωριστός φάκελος `code/training/reports/final_test/<εκτέλεση>/` ανά μοντέλο.
Φορητές αναφορές στο `docs/experiments/final_test/`. Κάθε αποτέλεσμα καταγράφει
protocol commit, evaluation-code commit, checkpoint/input hashes, εκδόσεις,
πλήθος clips και χρόνο εκτέλεσης. Καμία αντικατάσταση υπαρχόντων αποτελεσμάτων.

## 4. Συγκρίσεις και ισχυρισμοί της πτυχιακής

1. Κύρια test σύγκριση: XYZ ImageNet − XYZ scratch, διαφορά macro-F1 και accuracy
   σε ποσοστιαίες μονάδες. Η επαναληψιμότητα τριών seeds τεκμηριώνεται χωριστά
   από validation, όχι με test μέσο όρο που δεν υπολογίστηκε.
2. Δευτερεύουσα test σύγκριση: XYZ − motion και XYZ − FFT, όλα ImageNet/full/42.
   Περιγραφική σύγκριση σε συγκεκριμένο split, όχι γενική απόδειξη υπεροχής.
3. Head/partial/full και scratch/ImageNet σε motion/FFT: validation-only όπως
   ολοκληρώθηκαν. Σαφής διαχωρισμός validation-selection από τελική αξιολόγηση.
4. PKU test δεν πιστοποιεί επιτυχία MediaPipe/webcam. Το σχετικό κεφάλαιο
   παραμένει τεχνική επίδειξη με τους ήδη τεκμηριωμένους περιορισμούς.

## 5. Κανόνες μετά το πάγωμα και προϋπόθεση εκτέλεσης

Δεν αλλάζουν checkpoints, seeds, αρχιτεκτονική, preprocessing, υπερπαράμετροι,
κριτήριο επιλογής, σύνολο συγκρίσεων ή μετρικές βάσει test αποτελέσματος.
Ακόμη και αν άλλη ρύθμιση υπερέχει στο test, η αρχική επιλογή XYZ/ImageNet
παραμένει η validation-selected επιλογή· η διαφορά αναφέρεται ειλικρινά.
Δημοσιεύονται και οι τέσσερις προγραμματισμένες αξιολογήσεις, όχι μόνο οι ευνοϊκές.

Ο υπάρχων `06_evaluate.py` χρειάζεται μόνο προσαρμογές εκτέλεσης/αναφοράς πριν
χρησιμοποιηθεί: μοναδικοί output φάκελοι χωρίς overwrite, έλεγχοι αυτού του
πρωτοκόλλου, σαφή class labels στις μετρικές, αποθήκευση logits/count matrix
και οι παραπάνω ρυθμίσεις pacing. Δεν αλλάζει η λογική προβλέψεων. Οι αλλαγές
ελέγχονται με συνθετικά δεδομένα ή validation, όχι test, και καταγράφονται
σε ξεχωριστό commit πριν το πρώτο test inference.

Σε πραγματικό τεχνικό σφάλμα: διατήρηση αποτυχημένων artifacts, καταγραφή
αιτίας/διόρθωσης και επανάληψη μόνο για τεχνική αποκατάσταση των ίδιων τεσσάρων
checkpoint–dataset ζευγών. Καμία επανάληψη επειδή μια βαθμολογία είναι χαμηλή.
Τα hashes δεν αποδεικνύουν ιστορικό περιεχόμενο κάθε generated PNG· ο περιορισμός
της υπάρχουσας provenance παραμένει δηλωμένος.

**Δεν δόθηκε εντολή εκτέλεσης test σε αυτό το βήμα. Επόμενες αξιολογήσεις,
μετά την τεχνική προετοιμασία και εντολή εκτέλεσης: ακριβώς οι τέσσερις του §1.**
