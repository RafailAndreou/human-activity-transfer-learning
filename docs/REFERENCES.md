# Αρχικές βιβλιογραφικές πηγές
Έλεγχος σελίδων/περιλήψεων: 2026-09-09. Δεν αποτελεί ακόμη πλήρη
βιβλιογραφική ανασκόπηση· απαιτείται ανάγνωση πλήρους κειμένου για λεπτομερείς συγκρίσεις.

- **PKU-MMD: A Large Scale Benchmark for Continuous Multi-Modal Human Action Understanding**
  (Liu et al., 2017). https://arxiv.org/abs/1703.07475
  Πηγή για το αρχικό dataset και τη διάκριση ταξινόμησης αποσπασμάτων από
  συνεχή ανίχνευση. Τα μεγέθη της τοπικής μετατροπής τεκμηριώνονται χωριστά.
- **Deep Residual Learning for Image Recognition** (He et al., 2015).
  https://arxiv.org/abs/1512.03385
  Πηγή για residual learning. Δεν αποδεικνύει από μόνη της όφελος σε σκελετούς.
- **Skeleton based action recognition using translation-scale invariant image mapping and multi-scale deep cnn**
  (Li, He, Cheng, Chen and Dai, 2017).
  https://arxiv.org/abs/1704.05645
  Σχετική εργασία για αντιστοίχιση σκελετών σε εικόνες. Η δική μας υλοποίηση
  δεν πρέπει να περιγραφεί ως ακριβής αναπαραγωγή χωρίς έλεγχο.
- **Pose landmark detection guide**, Google AI Edge.
  https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
  Επίσημη τεκμηρίωση εντοπισμού στάσης. Ο εντοπισμός αρθρώσεων και η
  ταξινόμηση ενεργειών είναι διαφορετικά στάδια.
- **A Survey on Transfer Learning** (Pan and Yang, 2010).
  https://doi.org/10.1109/TKDE.2009.191
  Ορισμοί source/target domain και task, κατηγοριοποίηση μεταφοράς και
  επισήμανση της συνήθους υπόθεσης κοινής κατανομής. Ελέγχθηκε το πλήρες
  κείμενο στις 2026-09-10.
- **ImageNet: A Large-Scale Hierarchical Image Database** (Deng et al., 2009).
  https://doi.org/10.1109/CVPR.2009.5206848
  Πρωτογενής πηγή για το σύνολο εικόνων που αποτελεί το πεδίο πηγής της
  προεκπαίδευσης. Δεν χρησιμοποιείται ως απόδειξη επιτυχίας στους σκελετούς.
- **Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action
  Recognition** (Yan, Xiong and Lin, 2018).
  https://doi.org/10.1609/aaai.v32i1.12328
  Εναλλακτική αναπαράσταση που συνδέει αρθρώσεις χωρικά και χρονικά σε
  γράφο. Αναφέρεται για τοποθέτηση της μεθόδου, όχι ως άμεσα συγκρίσιμο
  baseline χωρίς κοινό πρωτόκολλο.
- **Domain-Adversarial Training of Neural Networks** (Ganin et al., 2016).
  https://www.jmlr.org/papers/v17/15-239.html
  Πρωτογενής πηγή για προσαρμογή όταν source και target ακολουθούν
  διαφορετικές αλλά σχετικές κατανομές. Η παρούσα υλοποίηση δεν εφαρμόζει
  DANN· χρησιμοποιεί επιβλεπόμενο fine-tuning αν συλλεχθούν webcam δείγματα.
- **A New Representation of Skeleton Sequences for 3D Action Recognition**
  (Ke et al., 2017).
  https://openaccess.thecvf.com/content_cvpr_2017/html/Ke_A_New_Representation_CVPR_2017_paper.html
  Πρωτογενής πηγή για εναλλακτική μετατροπή τροχιών σκελετού σε clips με
  κυλινδρικές συντεταγμένες και πολλαπλές χωρικές σχέσεις.
- **View Adaptive Recurrent Neural Networks for High Performance Human Action
  Recognition From Skeleton Data** (Zhang et al., 2017).
  https://openaccess.thecvf.com/content_iccv_2017/html/Zhang_View_Adaptive_Recurrent_ICCV_2017_paper.html
  Πρωτογενής πηγή για end-to-end προσαρμογή οπτικής γωνίας με recurrent
  μοντέλο. Δεν εφαρμόζεται στην παρούσα υλοποίηση.
- **Two-Stream Adaptive Graph Convolutional Networks for Skeleton-Based Action
  Recognition** (Shi et al., 2019).
  https://openaccess.thecvf.com/content_CVPR_2019/html/Shi_Two-Stream_Adaptive_Graph_Convolutional_Networks_for_Skeleton-Based_Action_Recognition_CVPR_2019_paper.html
  Πρωτογενής πηγή για προσαρμοζόμενη τοπολογία γράφου και χωριστά ρεύματα
  αρθρώσεων/οστών. Αναφέρεται ως ισχυρότερη εναλλακτική, όχι ως πειραματικό
  baseline της εργασίας.
