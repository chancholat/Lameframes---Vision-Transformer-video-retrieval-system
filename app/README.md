
Cmd to run es:
<!-- colima start -->
sudo chown chanhainguyen97:chanhainguyen97 /home/aic-24
sudo usermod -aG docker $(whoami)
newgrp docker



docker network create es-net --driver=bridge
docker pull docker.elastic.co/elasticsearch/elasticsearch:8.15.2 (only run once)

docker run -d --name es-container --net es-net -p 9200:9200 -e xpack.security.enabled=false -e discovery.type=single-node -it -m 1GB docker.elastic.co/elasticsearch/elasticsearch:8.15.2

start server

python server.py --config /home/aic-24/app/mutrixAiChallenge/flask/backend/config_FAISS_1024.json 


Sample API for es
curl -X GET "http://localhost:5001/api/fuzzy-sub-es?query=viet%20nam"
[
        {
                "video":"xxxxxxxxxxx",
                "frame": "sustitles",
                "_score": 12.80244, // matching score
               

        },
          {
                "_id":"xxxxxxxxxxx",
                "_index": "sustitles",
                "_score": 8.80244, // matching score
                "_source":{
                        "frames":["330","331","332"],
                        "text":"CEO Vietnam Airlines n\u00eau th\u1ef1c tr\u1ea1ng, nhi\u1ec1u chuy\u1ebfn bay \u0111\u00eam c\u1ee7a h\u00e3ng \u00ca Kh\u00e1ch.",
                        "video_id":"L23_V023"
                }

        }
]
curl -X GET "http://localhost:5001/api/match-sub-es?query=viet%20nam"



/// Start docker file 
docker run -d --name my-python-server-container \
  -p 5001:5001 \
  -v /Users/itn.hung.do/Documents/Study/AIC/frames-clip-ft:/Users/itn.hung.do/Documents/Study/AIC/frames-clip-ft \
  -v /Users/itn.hung.do/Documents/Study/AIC/map-frames:/Users/itn.hung.do/Documents/Study/AIC/map-frames \
  my-python-server
