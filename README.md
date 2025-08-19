<p align="center">
  <img src="./paper/lameframes.png" width="600" alt="centered image" />
</p>

Lameframes--Vision-Transformer-video-retrieval-system
==============================
Code from our paper: [lameframes: optimizing video event retrieval through strategic integration and individual strategy enhancement](https://link.springer.com/chapter/10.1007/978-981-96-4291-5_22)


```bibtex
@InProceedings{10.1007/978-981-96-4291-5_22,
author="Nguyen, Hai-Chan
and Nguyen-Dang, Tuong-Duy
and Le-Nguyen, Phuong-Thuy
and Huynh, Long
and Do, Khai-Hung",
editor="Buntine, Wray
and Fjeld, Morten
and Tran, Truyen
and Tran, Minh-Triet
and Huynh Thi Thanh, Binh
and Miyoshi, Takumi",
title="LameFrames: Optimizing Video Event Retrieval Through Strategic Integration and Individual Strategy Enhancement",
booktitle="Information and Communication Technology",
year="2025",
publisher="Springer Nature Singapore",
address="Singapore",
pages="268--279",
abstract="Video event retrieval task aims at retrieving video events from a large video collection that are semantically relevant to a given textual or visual query. There are several approaches have been introduced for this promising task, but overall, they can be categorized either as embedding-based techniques or concept-based techniques. Each of them has its advantages and an appropriately used context. The huge size of datasets often seen in this task is also a challenge for retrieval systems to work efficiently. This paper presents a comprehensive solution and application for video retrieval that addresses the challenges of speed and accuracy in large-scale datasets. Our approach integrates two complementary methods: an image semantic search using CLIP visual-textual embeddings together with an advanced FAISS vector retrieve index; and a concept-based search using optical character recognition (OCR) and automatic speech recognition (ASR) together with Elastic Text Search. In the first approach, we further implement four strategies that advantage and enhance the power of CLIP embeddings. Through experiments, we demonstrate that our approaches provide high accuracy and efficiency for video retrieval applications for a vast type of query. We also found that the quality of the query noticeably impacted the search results and the ability of end users to customize the search by modifying different factors also contributed to a quick and successful query.",
isbn="978-981-96-4291-5"
}
```

# What is in this repo?
We released the code for LameFrames, which won fourth prize in the [HCMC AI Challenge](https://aichallenge.hochiminhcity.gov.vn/) 2024. This is a system retrieves video frames similar to a text query or example image from a 500-hour dataset. You can find a youtbe demo [here](https://www.youtube.com/watch?v=w0PGdYxzoRs). It employs state-of-the-art techniques, including the CLIP Vision Transformer, FAISS vector database, and novel strategic re-ranking algorithms.

- **App**: The implementation of the flask backend app, including the FAISS vector datasbase and the implementation of all search strategies. 
- **Note book**: The notebooks used in preprocessing the video dataset from HCMC AI Challenge 2024, including: 
  - Extracting 
  - Automatic Speach Recoginition
  - Optical Chracteristic Recoginition 
  - Extracting Clip Vision Transformer feature 
- **Paper**: The accepted paper and poster at International Symposium on Information and Communication Technology 2024

|  Search strategies                             |
|------------------------------------------------|
|   Single Search                                |
|   Fusion Search                                |
|   Group Search                                 |
|   Hierarchy Search                             |
|   Image and Frane Related Search               |
|   OCR and ASR Coneptual keywork search         |

# Note on licenses
The authors do not provide the original and processed data of the HCM AI Challenge 2024 and are not responsible for any usage of this data outside of the contest scope. 

# Other resources
Check out [Lameframes React app](https://substack.com/home/post/p-145913061?source=queue) the frontend implementation of our system which was created by my friend Huynh-Long. This servered as the main weapon of our team in HCMC AI Challenge 2024.

# Acknowledgement
Thank you, Tuong-Duy Nguyen Dang for extracting and compresing the video keyframes, Huynh-Long for creating the wonderful UI webapp and for extracting ASR information, Phuong-Thuy Le-Nguyen for doing great work to extract OCR inforamtion and implemented various search strategies, and Hung Khai-Do for joining and completing the amazing elestic search and memory-safe embedding loading. 
