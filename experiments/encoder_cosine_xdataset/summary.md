# Encoder shift as paired cosine, four datasets x two encoders (T4.1, 2026-11-04)

Paired cos = cos(clean, corrupted) of the same test image, L2-normalized encoder embedding, mean over images, then over the ten corruptions. Same-class / different-class ref = mean cos over ALL pairs of distinct clean test images of the same / of different classes (exact, closed form). Above = share of images with paired cos > same-class ref (mean over corruptions). Full test sets.

| dataset | encoder | n | paired s1 | s2 | s3 | s4 | s5 | s3 cell range | s5 cell range | same-class ref | diff-class ref | above same s1 | s3 | s5 | above own-class s3 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| imagenet | openai | 50000 | 0.886 | 0.846 | 0.805 | 0.761 | 0.719 | 0.73–0.86 | 0.59–0.81 | 0.727 | 0.507 | 0.990 | 0.829 | 0.508 | 0.753 |
| imagenet | laion | 50000 | 0.847 | 0.799 | 0.740 | 0.669 | 0.574 | 0.57–0.88 | 0.37–0.80 | 0.616 | 0.327 | 0.991 | 0.837 | 0.425 | 0.797 |
| cub | openai | 5794 | 0.891 | 0.853 | 0.813 | 0.770 | 0.725 | 0.76–0.87 | 0.60–0.81 | 0.851 | 0.727 | 0.830 | 0.284 | 0.040 | 0.286 |
| cub | laion | 5794 | 0.878 | 0.833 | 0.776 | 0.701 | 0.581 | 0.63–0.87 | 0.29–0.77 | 0.785 | 0.577 | 0.961 | 0.563 | 0.156 | 0.534 |
| skincon | openai | 646 | 0.906 | 0.851 | 0.798 | 0.747 | 0.697 | 0.63–0.96 | 0.55–0.92 | 0.786 | 0.789 | 0.954 | 0.599 | 0.233 | 0.600 |
| skincon | laion | 646 | 0.879 | 0.813 | 0.744 | 0.675 | 0.606 | 0.57–0.95 | 0.43–0.91 | 0.721 | 0.727 | 0.951 | 0.580 | 0.233 | 0.582 |
| derm7pt | openai | 395 | 0.884 | 0.838 | 0.790 | 0.750 | 0.713 | 0.65–0.95 | 0.61–0.90 | 0.835 | 0.834 | 0.763 | 0.392 | 0.119 | 0.395 |
| derm7pt | laion | 395 | 0.873 | 0.820 | 0.765 | 0.712 | 0.653 | 0.65–0.94 | 0.48–0.89 | 0.827 | 0.822 | 0.765 | 0.302 | 0.109 | 0.302 |

## Per cell (paired cos)

### imagenet / openai

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| motion_blur | 0.885 | 0.844 | 0.779 | 0.715 | 0.684 |
| gaussian_noise | 0.862 | 0.823 | 0.747 | 0.661 | 0.591 |
| jpeg_compression | 0.882 | 0.853 | 0.838 | 0.796 | 0.744 |
| fog | 0.870 | 0.854 | 0.824 | 0.796 | 0.747 |
| random_pixel_dropout | 0.868 | 0.785 | 0.729 | 0.699 | 0.669 |
| salt_and_pepper | 0.866 | 0.798 | 0.739 | 0.698 | 0.654 |
| sparse_random_occlusion | 0.893 | 0.856 | 0.820 | 0.783 | 0.747 |
| patch_masking | 0.910 | 0.885 | 0.863 | 0.840 | 0.810 |
| row_column_dropout | 0.913 | 0.884 | 0.851 | 0.810 | 0.771 |
| structured_pixel_dropout | 0.905 | 0.881 | 0.854 | 0.809 | 0.771 |

### imagenet / laion

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| motion_blur | 0.803 | 0.751 | 0.669 | 0.577 | 0.522 |
| gaussian_noise | 0.772 | 0.693 | 0.572 | 0.460 | 0.372 |
| jpeg_compression | 0.808 | 0.792 | 0.774 | 0.709 | 0.625 |
| fog | 0.776 | 0.751 | 0.713 | 0.675 | 0.594 |
| random_pixel_dropout | 0.860 | 0.784 | 0.719 | 0.646 | 0.558 |
| salt_and_pepper | 0.843 | 0.747 | 0.662 | 0.577 | 0.471 |
| sparse_random_occlusion | 0.897 | 0.872 | 0.845 | 0.806 | 0.749 |
| patch_masking | 0.918 | 0.901 | 0.879 | 0.847 | 0.798 |
| row_column_dropout | 0.890 | 0.846 | 0.782 | 0.706 | 0.640 |
| structured_pixel_dropout | 0.899 | 0.858 | 0.784 | 0.684 | 0.415 |

### cub / openai

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| motion_blur | 0.926 | 0.882 | 0.810 | 0.734 | 0.687 |
| gaussian_noise | 0.892 | 0.853 | 0.783 | 0.693 | 0.596 |
| jpeg_compression | 0.863 | 0.851 | 0.836 | 0.799 | 0.747 |
| fog | 0.910 | 0.889 | 0.866 | 0.858 | 0.813 |
| random_pixel_dropout | 0.888 | 0.818 | 0.764 | 0.728 | 0.694 |
| salt_and_pepper | 0.887 | 0.830 | 0.783 | 0.744 | 0.699 |
| sparse_random_occlusion | 0.855 | 0.813 | 0.782 | 0.754 | 0.728 |
| patch_masking | 0.886 | 0.848 | 0.816 | 0.786 | 0.748 |
| row_column_dropout | 0.897 | 0.868 | 0.836 | 0.797 | 0.765 |
| structured_pixel_dropout | 0.905 | 0.878 | 0.854 | 0.808 | 0.778 |

### cub / laion

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| motion_blur | 0.879 | 0.834 | 0.763 | 0.667 | 0.593 |
| gaussian_noise | 0.836 | 0.756 | 0.634 | 0.481 | 0.332 |
| jpeg_compression | 0.845 | 0.827 | 0.811 | 0.755 | 0.678 |
| fog | 0.889 | 0.866 | 0.839 | 0.824 | 0.766 |
| random_pixel_dropout | 0.881 | 0.811 | 0.733 | 0.633 | 0.514 |
| salt_and_pepper | 0.865 | 0.786 | 0.704 | 0.601 | 0.450 |
| sparse_random_occlusion | 0.896 | 0.868 | 0.842 | 0.812 | 0.761 |
| patch_masking | 0.920 | 0.898 | 0.870 | 0.823 | 0.741 |
| row_column_dropout | 0.875 | 0.841 | 0.795 | 0.733 | 0.677 |
| structured_pixel_dropout | 0.890 | 0.843 | 0.771 | 0.683 | 0.295 |

### skincon / openai

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| motion_blur | 0.942 | 0.912 | 0.863 | 0.785 | 0.740 |
| gaussian_noise | 0.835 | 0.729 | 0.630 | 0.581 | 0.554 |
| jpeg_compression | 0.870 | 0.853 | 0.827 | 0.756 | 0.686 |
| fog | 0.919 | 0.891 | 0.840 | 0.800 | 0.720 |
| random_pixel_dropout | 0.873 | 0.748 | 0.680 | 0.649 | 0.616 |
| salt_and_pepper | 0.859 | 0.732 | 0.646 | 0.622 | 0.594 |
| sparse_random_occlusion | 0.945 | 0.921 | 0.889 | 0.837 | 0.777 |
| patch_masking | 0.970 | 0.964 | 0.956 | 0.944 | 0.923 |
| row_column_dropout | 0.954 | 0.920 | 0.868 | 0.787 | 0.705 |
| structured_pixel_dropout | 0.890 | 0.839 | 0.785 | 0.711 | 0.660 |

### skincon / laion

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| motion_blur | 0.908 | 0.856 | 0.773 | 0.679 | 0.624 |
| gaussian_noise | 0.770 | 0.660 | 0.567 | 0.513 | 0.482 |
| jpeg_compression | 0.857 | 0.833 | 0.802 | 0.674 | 0.575 |
| fog | 0.891 | 0.857 | 0.811 | 0.774 | 0.649 |
| random_pixel_dropout | 0.834 | 0.733 | 0.668 | 0.624 | 0.566 |
| salt_and_pepper | 0.844 | 0.723 | 0.626 | 0.570 | 0.531 |
| sparse_random_occlusion | 0.934 | 0.908 | 0.873 | 0.822 | 0.760 |
| patch_masking | 0.962 | 0.956 | 0.946 | 0.932 | 0.905 |
| row_column_dropout | 0.933 | 0.857 | 0.745 | 0.620 | 0.534 |
| structured_pixel_dropout | 0.856 | 0.751 | 0.628 | 0.543 | 0.429 |

### derm7pt / openai

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| motion_blur | 0.915 | 0.876 | 0.808 | 0.710 | 0.664 |
| gaussian_noise | 0.822 | 0.741 | 0.676 | 0.638 | 0.606 |
| jpeg_compression | 0.850 | 0.834 | 0.809 | 0.764 | 0.709 |
| fog | 0.900 | 0.873 | 0.828 | 0.805 | 0.756 |
| random_pixel_dropout | 0.830 | 0.717 | 0.653 | 0.656 | 0.651 |
| salt_and_pepper | 0.818 | 0.737 | 0.672 | 0.663 | 0.654 |
| sparse_random_occlusion | 0.942 | 0.917 | 0.883 | 0.834 | 0.776 |
| patch_masking | 0.961 | 0.954 | 0.945 | 0.928 | 0.902 |
| row_column_dropout | 0.949 | 0.908 | 0.851 | 0.774 | 0.709 |
| structured_pixel_dropout | 0.853 | 0.826 | 0.781 | 0.729 | 0.709 |

### derm7pt / laion

| corruption | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| motion_blur | 0.872 | 0.788 | 0.682 | 0.619 | 0.589 |
| gaussian_noise | 0.808 | 0.761 | 0.718 | 0.674 | 0.618 |
| jpeg_compression | 0.853 | 0.815 | 0.773 | 0.659 | 0.603 |
| fog | 0.901 | 0.876 | 0.835 | 0.799 | 0.710 |
| random_pixel_dropout | 0.822 | 0.754 | 0.715 | 0.686 | 0.648 |
| salt_and_pepper | 0.847 | 0.772 | 0.727 | 0.695 | 0.655 |
| sparse_random_occlusion | 0.936 | 0.908 | 0.871 | 0.822 | 0.766 |
| patch_masking | 0.960 | 0.952 | 0.942 | 0.922 | 0.886 |
| row_column_dropout | 0.931 | 0.842 | 0.730 | 0.627 | 0.574 |
| structured_pixel_dropout | 0.802 | 0.734 | 0.654 | 0.620 | 0.476 |

