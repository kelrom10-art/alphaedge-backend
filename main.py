import os, json, base64, logging, re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, File, UploadFile, Query, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

OPENAI_KEY = os.environ.get("OPENAI_API_KEY","")
FINNHUB_KEY = os.environ.get("FINNHUB_API_KEY","")
FINNHUB_BASE = "https://finnhub.io/api/v1"
TICKER_RE = re.compile(r'^[A-Z0-9.\-]{1,10}$')
MAX_BYTES = 10*1024*1024
ALLOWED_MIME = {"image/jpeg","image/png","image/webp"}
_oai = None
_http = None

def oai():
    global _oai
    if not _oai:
        if not OPENAI_KEY: raise HTTPException(500,"OPENAI_API_KEY not set")
        _oai = AsyncOpenAI(api_key=OPENAI_KEY)
    return _oai

def http():
    global _http
    if not _http or _http.is_closed:
        _http = httpx.AsyncClient(timeout=httpx.Timeout(5,read=15,write=5,pool=5))
    return _http

DISCLAIMER = "AI-generated analysis for educational purposes only. Not financial advice."

CHART_PROMPT = """You are a senior chartered market technician (CMT). Analyze the chart image and return ONLY a single valid JSON object, no markdown, no text outside JSON.
Also read the stock ticker from the image (top-left, title bar, or watermark). Set to null if unreadable.
Return exactly:
{"ticker":null,"company_name":null,"timeframe":"Unknown","asset_class":"Stock","trend":"Up","trend_strength":"Moderate","market_structure":"Uptrend","momentum":{"rsi_visible":false,"rsi_value":null,"rsi_signal":null,"macd_visible":false,"macd_signal":null,"macd_histogram":null},"volatility":{"level":"Medium","bb_visible":false,"bb_signal":null,"atr_assessment":null},"volume":{"level":"Normal","trend":"Flat","confirms_price":true,"divergence":false},"candlestick_patterns":[],"chart_patterns":[],"moving_averages":{"visible":false,"price_above_ma":null,"ma_crossover":null,"ma_slope":null},"key_levels":{"support":[],"resistance":[],"fibonacci_levels":[]},"elliott_wave":{"identifiable":false,"position":null,"notes":null},"sentiment":"Neutral","smart_money":"Neutral","trade_setup":{"recommendation":"Wait","confidence":"Low","entry_zone":null,"stop_loss":null,"target_1":null,"target_2":null,"risk_reward_ratio":null,"invalidation":"No clear setup"},"confluence_score":3,"explanation":"Analysis based on visible chart elements.","risk_warning":"Always use a stop loss.","disclaimer":"AI-generated analysis for educational purposes only."}
Replace all values with your actual analysis. Never fabricate price levels not visible in the chart."""

NEWS_PROMPT = """You are a senior financial news analyst. Analyze the news and return ONLY a single valid JSON object.
{"overall_sentiment":"Neutral","sentiment_score":50,"sentiment_trend":"Stable","articles_analyzed":0,"headlines":[],"catalyst_analysis":{"upcoming_catalysts":[],"recent_catalysts":[],"earnings_related":false,"analyst_activity":"None"},"summary":"No summary available.","key_points":[],"short_term_impact":"Neutral","long_term_impact":"Neutral","risk_factors":[],"opportunity_factors":[]}
Replace with your actual analysis based on the provided articles."""

def parse_json(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        nl = raw.find("\n")
        if nl != -1: raw = raw[nl+1:]
        if raw.endswith("```"): raw = raw[:-3]
    return json.loads(raw.strip())

@asynccontextmanager
async def lifespan(app):
    logger.info("AlphaEdge Backend starting")
    if not OPENAI_KEY: logger.warning("OPENAI_API_KEY not set")
    if not FINNHUB_KEY: logger.warning("FINNHUB_API_KEY not set")
    yield
    logger.info("AlphaEdge Backend stopping")

app = FastAPI(title="AlphaEdge Backend", version="3.0", lifespan=lifespan,
              docs_url="/docs" if os.environ.get("ENV","dev")=="dev" else None, redoc_url=None)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["GET","POST"], allow_headers=["*"])

@app.exception_handler(Exception)
async def global_err(req, exc):
    logger.error("Unhandled: %s", exc)
    return JSONResponse(500, {"detail":"Server error. Try again.", "disclaimer": DISCLAIMER})

@app.get("/health")
def health(): return {"status":"ok","service":"AlphaEdge","version":"3.0"}

async def analyze_image(b64, mime):
    r = await oai().chat.completions.create(
        model="gpt-4o",
        messages=[{"role":"system","content":CHART_PROMPT},
                  {"role":"user","content":[
                      {"type":"image_url","image_url":{"url":f"data:{mime};base64,{b64}","detail":"high"}},
                      {"type":"text","text":"Analyze this chart. Extract ticker if visible. Return full JSON."}
                  ]}],
        max_tokens=2000, temperature=0.15)
    result = parse_json(r.choices[0].message.content)
    result["disclaimer"] = DISCLAIMER
    return result

async def summarize_news(ticker, articles):
    lines = [f"Stock: {ticker}\n\nNews:\n"]
    for i, a in enumerate(articles[:20],1):
        ts = a.get("datetime",0)
        if isinstance(ts,int):
            ds = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
        else: ds = str(ts)[:10]
        lines.append(f"{i}. [{a.get('source','?')} | {ds}] {a.get('headline','')}")
        if a.get("summary"): lines.append(f"   {a['summary'][:200]}")
    r = await oai().chat.completions.create(
        model="gpt-4o",
        messages=[{"role":"system","content":NEWS_PROMPT},
                  {"role":"user","content":f"Analyze news for {ticker}:\n\n"+ "\n".join(lines)}],
        max_tokens=2000, temperature=0.15)
    result = parse_json(r.choices[0].message.content)
    result["ticker"] = ticker
    result["disclaimer"] = DISCLAIMER
    return result

async def fetch_news(ticker):
    if not FINNHUB_KEY: raise HTTPException(500,"FINNHUB_API_KEY not set")
    to = datetime.now().strftime("%Y-%m-%d")
    frm = (datetime.now()-timedelta(days=30)).strftime("%Y-%m-%d")
    r = await http().get(f"{FINNHUB_BASE}/company-news",
                         params={"symbol":ticker,"from":frm,"to":to,"token":FINNHUB_KEY})
    r.raise_for_status()
    arts = r.json()
    if not isinstance(arts,list): return []
    arts = [a for a in arts if a.get("headline","").strip()]
    arts.sort(key=lambda a: a.get("datetime",0), reverse=True)
    return arts[:20]

@app.post("/analyze-chart")
async def analyze_chart(image: UploadFile = File(...)):
    if image.content_type not in ALLOWED_MIME:
        raise HTTPException(415, f"Use JPEG, PNG or WebP. Got: {image.content_type}")
    data = await image.read()
    if len(data) > MAX_BYTES: raise HTTPException(413,"Image too large (max 10MB)")
    if not data: raise HTTPException(400,"Empty file")
    b64 = base64.b64encode(data).decode()
    result = await analyze_image(b64, image.content_type)
    return result

@app.post("/analyze-full")
async def analyze_full(image: UploadFile = File(...)):
    if image.content_type not in ALLOWED_MIME:
        raise HTTPException(415, f"Use JPEG, PNG or WebP")
    data = await image.read()
    if len(data) > MAX_BYTES: raise HTTPException(413,"Image too large")
    if not data: raise HTTPException(400,"Empty file")
    b64 = base64.b64encode(data).decode()
    chart = await analyze_image(b64, image.content_type)
    ticker = chart.get("ticker")
    news = None
    if ticker:
        try:
            arts = await fetch_news(ticker)
            if arts: news = await summarize_news(ticker, arts)
            else: news = {"note": f"No recent news for {ticker}."}
        except Exception as e:
            logger.warning("News failed for %s: %s", ticker, e)
            news = {"note": f"News unavailable: {str(e)}"}
    else:
        news = {"note":"Ticker not detected. Search manually in the News tab."}
    return {"chart_analysis": chart, "news_analysis": news}

@app.get("/news-analysis")
async def news_analysis(ticker: str = Query(..., min_length=1, max_length=10)):
    ticker = ticker.upper().strip()
    if not TICKER_RE.match(ticker):
        raise HTTPException(400, f"Invalid ticker: {ticker}")
    arts = await fetch_news(ticker)
    if not arts: raise HTTPException(404, f"No news found for {ticker}")
    return await summarize_news(ticker, arts)

@app.get("/legal/disclaimer")
def disclaimer():
    return {"disclaimer": DISCLAIMER, "short": DISCLAIMER}

@app.get("/legal/terms")
def terms():
    return {"version":"1.0","disclaimer": DISCLAIMER,
            "terms":"This app is for educational purposes only. Not financial advice."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.environ.get("PORT",8000)), reload=True)
