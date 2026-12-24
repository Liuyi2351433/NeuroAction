# FBM motion evaluator

FBM uses the [pretrained motion evaluator](https://github.com/EricGuo5513/text-to-motion#pre-trained-models) released by [Guo et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Guo_Generating_Diverse_and_Natural_3D_Human_Motions_From_Text_CVPR_2022_paper.pdf) for FID and Diversity.

Download [t2m.zip](https://drive.google.com/file/d/1IgrFCnxeg4olBtURUHimzS03ZI0df_6W/view?usp=sharing) and copy `t2m/text_mot_match/model/finest.tar` into this directory, preserving the path. The [configuration](t2m/Comp_v6_KLD01/opt.txt) is included.

Expected SHA-256 for `finest.tar`

`881e45bea6fb84b15eca6e7cdd75d602b58a72f2038c223ee96ab75d4f684ada`

[FBM setup](../README.md#fbm-setup) · [Evaluator code](../T2M/models/evaluator_wrapper.py)
