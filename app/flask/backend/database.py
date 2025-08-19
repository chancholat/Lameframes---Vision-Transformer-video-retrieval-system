import numpy as np
from glob import glob
from utils import SLASH
import open_clip
import torch
import faiss
import logging
from itertools import groupby
# from operator import itemgetter
import pandas as pd
import os

import faulthandler
faulthandler.enable()


# Create a logger specific to this module
logger = logging.getLogger(__name__)


# abstract class for dataset
class Dataset:
    def __init__(self, mapping_path, features_path):
        
        #read video and keyframe mapping 
        # self.all_keyframe = glob(f"{keyframes_path}{SLASH}*{SLASH}*.jpg")
        self.all_mapping = os.listdir(mapping_path)
        self.all_mapping = [v.split('.')[0] for v in self.all_mapping]
        self.all_video = glob(f"{features_path}{SLASH}*{SLASH}*.npy")
        self.all_video = [v.rsplit(SLASH, 1)[-1].split('.')[0] for v in self.all_video]
        self.embedding_dict = None
        self.video_keyframe_dict = None
        self.dataset = None

        video_keyframe_dict = {}

        # for kf in self.all_keyframe:
        #     _, vid, kf = kf[:-4].rsplit(SLASH,2)
        #     if vid not in video_keyframe_dict.keys():
        #         video_keyframe_dict[vid] = [kf]
        #     else:
        #         video_keyframe_dict[vid].append(kf)
        # for k,v in video_keyframe_dict.items():
        #     video_keyframe_dict[k] = sorted(v)

        for mapping in self.all_mapping:
            video_name = mapping
            map_frame_path = os.path.join(mapping_path, mapping + '.csv')
            map_frame_df = pd.read_csv(map_frame_path)
            # video_keyframe_dict[video_name] = map_frame_df['n'].to_list()
            video_keyframe_dict[video_name] = [str(i) for i in map_frame_df['n'].to_list()]


        for k,v in video_keyframe_dict.items():
            video_keyframe_dict[k] = sorted(v)

        self.video_keyframe_dict = video_keyframe_dict
        
        # read clip embeddings
        embedding_dict = {}

        for v in self.all_video:
            video_type = v.split("_")[0]
            # need to change the name of the folder contain clip features of a video type to clip-features_{video_type} 
            # i.e clip-features_L01, ...
            clip_path = f"{features_path}{SLASH}frames-clip-ft_{video_type}{SLASH}{v}.npy"
            a = np.load(clip_path)
            embedding_dict[v] = {}
            
            if len(self.video_keyframe_dict[v]) != len(a):
                # print 2 numbers
                print(len(self.video_keyframe_dict[v]), len(a))
                raise ValueError(f"Number of embeddings do not match with number of frames in video {v}")
            for i,k in enumerate(self.video_keyframe_dict[v]):
                embedding_dict[v][k] = a[i]

        self.embedding_dict = embedding_dict

    def crate_dataset(self):
        raise NotImplementedError

    def single_search(self, query):
        raise NotImplementedError

    def format_response(self, results):
        raise NotImplementedError  

class FAISSDataset(Dataset):

    # can be move to config file later 
    # TEXT_EMBEDDING_DIM = 768
    # TEXT_EMBEDDING_MODEL = 'ViT-L-14'
    # TEXT_EMBEDDING_DIM = 512
    # TEXT_EMBEDDING_MODEL = 'ViT-B-32'
    # TEXT_EMBEDDING_PRETRAINED = 'openai'

    def __init__(self, mapping_path, features_path, config):

        self.TEXT_EMBEDDING_DIM = config["TEXT_EMBEDDING_DIM"]
        self.TEXT_EMBEDDING_MODEL = config["TEXT_EMBEDDING_MODEL"]
        self.TEXT_EMBEDDING_PRETRAINED = config["TEXT_EMBEDDING_PRETRAINED"]

        super().__init__(mapping_path, features_path)
        self.dataset = self.crate_dataset()

        # create vit model for text embdding 
        self.tokenizer = open_clip.get_tokenizer(self.TEXT_EMBEDDING_MODEL)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name=self.TEXT_EMBEDDING_MODEL, pretrained=self.TEXT_EMBEDDING_PRETRAINED)  
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        self.device = device

    def crate_dataset(self):
        embeddings = []
        keys = []

        for video_name, keyframes in self.embedding_dict.items():
            for keyframe_id, vector in keyframes.items():
                embeddings.append(vector)
                keys.append((video_name, keyframe_id))
        
        self.keys = keys

        # Convert to numpy array
        embeddings = np.stack(embeddings)  # Shape (num_embeddings, 768)
        embeddings = embeddings.astype('float32')
        self.embeddings  = embeddings
        
        assert embeddings.dtype == np.float32, "Embeddings should be in float32 format."
        
        # Assert to check for NaN or Inf values
        assert not np.isnan(embeddings).any(), "Embeddings contain NaN values!"
        assert not np.isinf(embeddings).any(), "Embeddings contain Inf values!"
        
        # index = faiss.IndexFlatIP(self.TEXT_EMBEDDING_DIM) # IP = Inner Product, which can be used for cosine similarity
        # # Normalize the embeddings to make cosine similarity work
        # faiss.normalize_L2(embeddings)
        # # Add embeddings to the index
        # index.add(embeddings)
        # # Optional: Check the number of vectors indexed
        # # print(f"Number of vectors indexed: {index.ntotal}")
        index = self.create_cpu_index(embeddings, self.TEXT_EMBEDDING_DIM)
        return index


    def create_cpu_index(self, embeds, size):
        # Create a FAISS index for cosine similarity (dot product index, normalized)
        index = faiss.IndexFlatIP(size)  # IP = Inner Product, which can be used for cosine similarity

        # Normalize the embeddings to make cosine similarity work
        faiss.normalize_L2(embeds)

        # Add embeddings to the index
        index.add(embeds)

        return index
    

    def create_exclusive_index(self, black_list, embeddings, keys):
        embeddings = [vec for vec, key in zip(embeddings, keys) if key[0] not in black_list]
        new_keys = [key for key in keys if key[0] not in black_list]
        # Convert to numpy array
        embeddings = np.stack(embeddings)  # Shape (num_embeddings, 768)
        
        # Ensure the embeddings are of type float32, as required by faiss
        embeddings = embeddings.astype('float32')
        size = self.TEXT_EMBEDDING_DIM
        index = self.create_cpu_index(embeddings, size)
        return new_keys, index
    
    

    def single_search(self, query, k, black_list=[], is_endformat=True):
        text = self.tokenizer([query])
        with torch.no_grad(), torch.cuda.amp.autocast():
            text_features = self.model.encode_text(text)
        
        if black_list is not None and len(black_list) != 0:
            keys, index = self.create_exclusive_index(black_list, self.embeddings, self.keys)
        else :
            keys = self.keys
            index = self.dataset

        text_features = text_features.cpu().numpy()
        # Normalize the text embedding for cosine similarity search
        faiss.normalize_L2(text_features)

        # Perform the search
        scores, indices = index.search(text_features, k)

        return self.format_response(indices=indices, distances=scores, used_keys=keys, is_endformat=is_endformat, query=query)

    
    def fusion_query(self, fact_queries):
        weights = list(fact_queries.values())
        queries = list(fact_queries.keys())

        # get text embeds
        text_embeds = []
        for query in queries:
            text = self.tokenizer([query])
            with torch.no_grad(), torch.cuda.amp.autocast():
                text_features = self.model.encode_text(text)
                text_features = text_features.cpu().numpy()
                faiss.normalize_L2(text_features)
                text_embeds.append(text_features)

        # append fusion text ebeding to text_embed
        # normalize weights
        weights = np.array(weights)
        weights = weights/weights.sum()

        # sum product of each embed with its normalize weight, each weight is a scalar
        text_weighted_embeds = [text_embeds[i]*weights[i] for i in range(len(text_embeds))]
        fusion_text_embeds = np.sum(text_weighted_embeds, axis=0)
        return fusion_text_embeds

    # given a dictionary of queries, perform search on the fusioned of all factoried queries
    def fusion_search(self, queries, k=30, used_index=None, used_keys=None):
        """
        Input: 
            queries: dictionary of factorized queries to be fusioned, key is the query and value is the weight
                    i.e: queries = {
                                "Three shoppers are closely examining the food counter, with one holding a red shopping basket. Above them, numerous signs display prices and special offers, indicating a promotional sale. Next, one of the shoppers is putting a meat item to the basket together with some other grocery items.": 0.5,
                                "one shopper holding a red shopping basket at food counter": 5,
                                "Three shoppers are closely examining the food counter": 2,
                                "food counter": 6,
                            }
            k: number of results to return
            used_index: faiss index to search, default is self.dataset. If other index is used, it should be passed
            used_keys: keys of the index, default is self.keys. If other keys is used, it should be passed corresponding to used_index

        """
        
        # initialize used_index and used_keys with default all video range
        used_index = self.dataset if used_index is None else used_index
        used_keys = self.keys if used_keys is None else used_keys

        fusion_text_embeds = self.fusion_query(queries)
        scores, indices = used_index.search(fusion_text_embeds, k)

        return self.format_response(indices=indices, distances=scores, used_keys=used_keys, query=queries)
    
    # given a video name, perform search on the index range of all keyframes in this video name
    def local_search(self, query, video_name, k=30, use_with_fusion=False, fact_queries=None, fusion_text_embeds=None, is_endformat=True):
    
        """
        Input: 
            query: query to search
            video_name: video name to search
            k: number of results to return
            use_with_fusion: if true, use fusion_search to perform search. If true, either fact_queries or fusion_text_embeds should be provided
            fact_queries: dictionary of factorized queries to be fusioned, key is the query and value is the weight. 
            fusion_text_embeds: if fact_queries is not provided, fusion_text_embeds should be provided. 
            is_endformat: if true, return the result in end format, else return the result in the format of [(key, distance)]
        """
        sub_keys = []
        sub_embeddings = []

        # Get the embeddings and keys for the video
        for keyframe_id, vector in self.embedding_dict[video_name].items():
            sub_embeddings.append(vector)
            sub_keys.append((video_name, keyframe_id))

        # Create a new index for the video
        sub_embeddings = np.stack(sub_embeddings)
        sub_embeddings = sub_embeddings.astype('float32')
        sub_index = faiss.IndexFlatIP(self.TEXT_EMBEDDING_DIM) 
        faiss.normalize_L2(sub_embeddings)
        sub_index.add(sub_embeddings)

        scores, indices = None, None
        if not use_with_fusion:
            text = self.tokenizer([query])
            with torch.no_grad(), torch.cuda.amp.autocast():
                text_features = self.model.encode_text(text)

            text_features = text_features.cpu().numpy()
            faiss.normalize_L2(text_features)

            # Perform the search
            scores, indices = sub_index.search(text_features, k)

        else:
            if fact_queries is None and fusion_text_embeds is None:
                raise ValueError("fact_queries or fusion_text_embeds must be provided if use_with_fusion is True")

            fusion_text_embeds = self.fusion_query(fact_queries) if fusion_text_embeds is None else fusion_text_embeds

            # Perform the search
            scores, indices = sub_index.search(fusion_text_embeds, k)

        return self.format_response(indices=indices, distances=scores, used_keys=sub_keys, is_endformat=is_endformat, query=query)
    
    # Perform group search, group continuous keyframes in the same video
    # def group_video_search(self, query, k=30, step=1):
    #     """
    #     Input:
    #         query: query to search
    #         k: total number of keyframes to return
    #         step: maximum difference between keyframe_id of two continuous keyframes in the same video
    #     """

    #     # Step 0: Perform the search
    #     results = self.single_search(query, k, is_endformat=False)

    #     # Sort continuous keys.keyframe_id become many subarray, which array have more item first
    #     # Step 1: Sort the results by video_name (x[0][0]) and keyframe_id (x[0][1])
    #     results_sorted = sorted(results, key=lambda x: (x[0][0], int(x[0][1])))

    #     # Step 2: Group continuous keyframe_ids for each video_name
    #     grouped_results = []
    #     for video_name, group in groupby(results_sorted, key=lambda x: x[0][0]):
    #         group = list(group)
    #         temp_group = []
    #         for item in group:
    #             if not temp_group or int(item[0][1]) <= int(temp_group[-1][0][1]) + step:
    #                 temp_group.append(item)
    #             else:
    #                 grouped_results.append(temp_group)
    #                 temp_group = [item]
    #         if temp_group:
    #             grouped_results.append(temp_group)

    #     # Step 3: Sort the subarrays by their length (more items first)
    #     grouped_results_sorted = sorted(grouped_results, key=len, reverse=True)

    #     return self.format_grouped_respond(grouped_results_sorted)

    def group_video_search(self, queries, k=30, black_list=[], step=1, sort_by="length"):

        # Step 1: Tokenize the queries
        text = self.tokenizer(queries)

        # Step 2: Encode the text (queries) into features
        with torch.no_grad(), torch.cuda.amp.autocast():
            text_features = self.model.encode_text(text)

        text_features = text_features.cpu().numpy()

        # Step 3: Normalize the text features for cosine similarity search
        faiss.normalize_L2(text_features)

        if black_list is not None and len(black_list) != 0:
            keys, index = self.create_exclusive_index(black_list, self.embeddings, self.keys)
        else :
            keys = self.keys
            index = self.dataset

        # Step 4: Perform the search for all queries at once
        scores, indices = index.search(text_features, k)

        # Step 5: Aggregate the results
        all_results = []
        for i, query_scores in enumerate(scores):
            results = [(keys[idx], query_scores[j]) for j, idx in enumerate(indices[i])]
            all_results.extend(results)

        # Step 6: Sort the aggregated results by video_name and keyframe_id
        results_sorted = sorted(all_results, key=lambda x: (x[0][0], int(x[0][1])))

        # Step 7: Group continuous keyframe_ids for each video_name
        grouped_results = []
        for video_name, group in groupby(results_sorted, key=lambda x: x[0][0]):
            group = list(group)
            temp_group = []
            for item in group:
                if not temp_group or int(item[0][1]) <= int(temp_group[-1][0][1]) + step:
                    temp_group.append(item)
                else:
                    grouped_results.append(temp_group)
                    temp_group = [item]
            if temp_group:
                grouped_results.append(temp_group)

        # Step 8: Sort the grouped results first by their length, and then by total score if lengths are equal
        def group_score(group):
            return sum(item[1] for item in group)  # Using item[1] which contains the score
        def max_score(group):
            return  max([item[1] for item in group])
        def average_score(group):
            return group_score(group)/ len(group)

        if sort_by == "length":
            score_cal = group_score
            grouped_results_sorted = sorted(
                grouped_results,
                key=lambda g: (len(g), group_score(g)),
                reverse=True  # Sort by descending order of length and score
            )
        elif sort_by == "average":
            score_cal = average_score
            grouped_results_sorted = sorted(
                grouped_results,
                key=lambda g :average_score(g) ,
                reverse=True  # Sort by descending order of length and score
            )
        else: 
            # sort_by == "max"
            score_cal = max_score
            grouped_results_sorted = sorted(
                grouped_results,
                key=lambda g: max_score(g),
                reverse=True  # Sort by descending order of length and score
            )
                

        return self.format_grouped_respond(grouped_results=grouped_results_sorted, query=queries)

        
    # Perform hierachical search, first search on all videos, then for each video, search on its keyframes 
    def hierarchy_search(self, query, k1=30, k2=10, use_with_fusion=False, fact_queries=None, sort_by="average"):
        """
        Input:
            query: query to search
            k1: number of results to return for the first search among all videos
            k2: number of results to return for the second search among keyframes of each video
            use_with_fusion: if true, use fusion_search to perform search on the second search
            fact_queries: dictionary of factorized queries to be fusioned, key is the query and value is the weight
        """

        # Step 1: Perform the first search on all videos
        first_results = self.single_search(query, k=k1, is_endformat=False)

        # Step 2: Group the results by video_name and sort the groups by the maximum score in each group
        video_sorted_results = sorted(first_results, key=lambda x: x[0][0]) # the sort operation is necessary for groupby to work
        grouped_results =  groupby(video_sorted_results, key=lambda x: x[0][0]) # group by video_name, return a dictionary with key is video_name and value is a groupby object
        grouped_results = [(gr_key, [vid_score[1] for vid_score in list(gr_result)]) for gr_key, gr_result in grouped_results] # convert groupby object to list of scores for each video
        # sorted_gr_res = sorted(grouped_results, key=lambda x: max(x[1]), reverse=True)

        # Step 3: Perform the second search on the keyframes of each video
        second_results = []
        fusing_text_embeds = self.fusion_query(fact_queries) if fact_queries is not None else None
        for vid_name, score_list in grouped_results:
            local_vid_res = self.local_search(query, vid_name, k=k2, use_with_fusion=use_with_fusion, fusion_text_embeds=fusing_text_embeds, is_endformat=False)
            second_results.append(local_vid_res)

        if sort_by == "sum":
            score = lambda x: sum([item[1] for item in x])
        elif sort_by == "average":
            score = lambda x: sum([item[1] for item in x]) / len(x)
        else :
            score = lambda x: max([item[1] for item in x])

        second_results = sorted(second_results, key=lambda x: score(x), reverse=True)

        return self.format_grouped_respond(grouped_results=second_results, query=query)
    
    def search_with_img(self, img, k=30):

        preprocess_img = self.preprocess(img)
        img_tensor = preprocess_img.unsqueeze(0).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            img_embeds = self.model.encode_image(img_tensor)
            img_embeds = img_embeds.cpu().numpy()
            faiss.normalize_L2(img_embeds)

        scores, indices = self.dataset.search(img_embeds, k)
        return self.format_response(indices=indices, distances=scores, query="image")
    
    def search_with_frame(self, frame_id, frame_video, k=30):
        frame_id = str(frame_id)
        frame_video = str(frame_video)
        try :
            frame_embed = self.embedding_dict[frame_video][frame_id]
        except KeyError as e:
        # Handle the case where the video or frame ID does not exist in the dictionary
            print(f"KeyError: {e}. Check if 'frame_video' and 'frame_id' are correct.")
            message = f"KeyError: {e}. Check if 'frame_video' and 'frame_id' are correct."
            return {'message': message}
        frame_embed_np = np.array([frame_embed])
        scores, indices = self.dataset.search(frame_embed_np, k)
        return self.format_response(indices=indices, distances=scores, query="image")

    
    # Retrieve the corresponding video names and keyframe IDs
    def format_response(self, indices, distances, query="query", used_keys=None, is_endformat=True):

        # Initialize used_keys with default all video range
        used_keys = self.keys if used_keys is None else used_keys
        
        results = []
        if is_endformat:
            for i, (index, distance) in enumerate(zip(indices[0], distances[0])):
                video_name, keyframe_id = used_keys[index]
                results.append({
                    "video": video_name,
                    "frameid": keyframe_id,
                    "distance": distance
                })

            return {"result": results, "query": query}
            
        else:
            results = [(used_keys[i], distances[0][j]) for j, i in enumerate(indices[0])]
        return results
    
    def format_grouped_respond(self, grouped_results,  query="query"):
        results = []
        for group in grouped_results:
            video_name = group[0][0][0]
            gr_format = []
            for item in group:
                gr_format.append({"video": item[0][0], "frameid": item[0][1], "distance": item[1]})
            results.append({"video group": video_name, "results": gr_format})
        
        return {"result": results, "query": query}

