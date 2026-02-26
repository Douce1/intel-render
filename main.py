import random
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import httpx
import os  # 환경변수 접근을 위한 모듈
from dotenv import load_dotenv # .env 파일 로딩 라이브러리
import joblib
from schemas import SalesInput, SalesOutput  # pydantic 모델 import
import pandas as pd

load_dotenv()  # .env 파일 로딩

# -------------------
# 모델 로드
# -------------------
model = joblib.load('ml/ad.pkl')
ad_model = model['model']
print('✅모델 로드 완료!')
print(f"저장 당시 sklearn 버전: {model['sklearn_version']}")


app = FastAPI()

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,           # 위에서 지정한 주소만 허용
    allow_credentials=True,
    allow_methods=["*"],             # 모든 HTTP 메서드(GET, POST 등) 허용
    allow_headers=["*"],             # 모든 헤더 허용
)

@app.get("/")
def home():
    return {"message" : "여기는 home입니다."}

@app.get("/about")
def about():
    return {
        "name": "김철수",
        "phone": "010-123-4567",
        "address": "서울시 종로구"
    }   
    
# 명언 리스트
@app.get("/quotes")
def quotes():
    quotes = [
        "성공은 준비된 자에게 찾아온다.",
        "노력은 배신하지 않는다.",
        "오늘 걷지 않으면 내일은 뛰어야 한다.",
        "늦었다고 생각할 때가 진짜 너무 늦었다",
        "나까지 나설 필요 없다",
        "일찍 일어나는 새가 피곤하다.",
        "원수는 회사에서 만난다."
    ]
    return {"quotes": random.choice(quotes)}

# 랜덤 동물
@app.get("/animal")
def random_animal():
    characteristics = ["귀여운", "용감한", "느긋한", "쏘 쿨한"]
    animals = ["고양이", "강아지", "햄스터", "너구리"]   
    return { "characteristic" : random.choice(characteristics), 
            "animal" :random.choice(animals)} 
    
# 고양이 사진 실습 예제
@app.get("/random_cat")
def get_random_cat():
        # 외부 api로부터 데이터를 받아오기
        url = "https://api.thecatapi.com/v1/images/search?limit=6"
        response = httpx.get(url)
        cats = response.json()
        
        # 받아온 데이터 리턴하기 (중개만 하기)
        return cats
    
# 축제 데이터
@app.get("/festival")
def get_festivals():
    
    service_key = os.getenv("FESTIVAL_SERVICE_KEY")
    #데이터를 받아오기
    url = 'http://api.data.go.kr/openapi/tn_pubr_public_cltur_fstvl_api'
    params ={'serviceKey' : service_key,
             'pageNo' : '1', 
             'numOfRows' : '100',
             'type' : 'json'}
    response = httpx.get(url, params=params)
    data = response.json()
    
    # 받아온 데이터 리턴하기
    return data["response"]["body"]["items"]

# 광고비에 따른 판매량 예측
@app.post("/sales_predict" , response_model=SalesOutput)
def sales_predict(data: SalesInput): 
    
    # 모델에 입력할 데이터 준비    
    features = [[data.tv, data.radio, data.newspaper ]]        
    X = pd.DataFrame(features, columns=['TV', 'Radio', 'Newspaper'])
    
    # 예측 수행
    prediction = ad_model.predict(X)[0]

    # 결과 반환
    return SalesOutput(predicted_sales=round(float(prediction), 2))