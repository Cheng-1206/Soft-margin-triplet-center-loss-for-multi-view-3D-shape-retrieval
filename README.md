# PyTorch code for Soft margin triplet-center loss for multi-view 3D shape retrieval  
Code is tested on Python 3.6 and PyTorch 0.4.1

First, download images and put it under ```modelnet40_images_new_12x```:  
[Shaded Images (1.6GB)](http://supermoe.cs.umass.edu/shape_recog/shaded_images.tar.gz)  

Command for training:  
```python train_mvcnn.py -name mvcnn -num_models 1000 -weight_decay 0.001 -num_views 12 -cnn_name vgg11```

  
  

[Project webpage](https://people.cs.umass.edu/~jcsu/papers/shape_recog/)  
[Depth Images (1.6GB)](http://supermoe.cs.umass.edu/shape_recog/depth_images.tar.gz)  

[Blender script for rendering shaded images](http://people.cs.umass.edu/~jcsu/papers/shape_recog/render_shaded_black_bg.blend)  
[Blender script for rendering depth images](http://people.cs.umass.edu/~jcsu/papers/shape_recog/render_depth.blend)  


## Paper
**Soft margin triplet-center loss for multi-view 3D shape retrieval**
Ruting Cheng, Fuzhou Wang, Tianmeng Zhao, Hongmin Liu, and Hui Zeng
*International Journal of Pattern Recognition and Artificial Intelligence 36, no. 04 (2022): 2250017*

## Reference
**Multi-view convolutional neural networks for 3d shape recognition**
Hang Su, Subhransu Maji, Evangelos Kalogerakis, and Erik Learned-Miller
*In Proceedings of the IEEE international conference on computer vision, pp. 945-953. 2015*

**Triplet-center loss for multi-view 3d object retrieval**
Xinwei He, Yang Zhou, Zhichao Zhou, Song Bai, and Xiang Bai
*In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 1945-1954. 2018*
