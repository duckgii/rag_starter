<div align="center">

# 14 CFR Agentic RAG

**미국 항공 규정(14 CFR) 질문에, 실제로 읽은 조항만 인용해 답하는 에이전트형 RAG 챗봇**

![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![Claude](https://img.shields.io/badge/Claude_Sonnet_4.6_·_Haiku_4.5-D97757?style=flat-square&logo=anthropic&logoColor=white)
![sentence-transformers](https://img.shields.io/badge/sentence--transformers-FF6F00?style=flat-square)
![React](https://img.shields.io/badge/React_+_Vite-61DAFB?style=flat-square&logo=react&logoColor=black)
![SSE](https://img.shields.io/badge/SSE_Streaming-6366F1?style=flat-square)

</div>

> 시애틀 창업 연수(2026 여름)의 Context Management 과제에서 시작한 프로젝트입니다. 과제 템플릿을 바탕으로, 규정 문서의 구조를 따라 읽는 에이전트로 다시 만들었습니다.

## 왜 만들었나

"자가용 조종사 최소 비행시간은?" 같은 규정 질문의 답은 보통 한 섹션 안에 흩어져 있고, 그 섹션이 참조하는 다른 섹션에 기대고 있습니다. PDF를 고정 크기로 잘라 임베딩하면 정답 섹션이 비슷한 청크들 사이에서 17위쯤으로 밀리고 내용도 여러 조각으로 쪼개졌습니다.

규정은 `§ 61.109`처럼 번호가 붙은 계층 구조입니다. 그래서 문서를 섹션 단위로 인덱싱하고, 모델이 사람처럼 목차를 찾고 섹션을 통째로 읽고 상호참조를 따라가게 했습니다.

## 구조

```
documents/*.pdf  (14 CFR Part 61, 67, 71, 73, 91, Vol.1)
      │  python indexer.py
      ▼
sections.pkl     섹션 단위 인덱스 (제목 + 본문 앞 500자 임베딩)
index.pkl        고정 크기 청크 인덱스 (비교용 베이스라인)
      │
      ▼
agent.py         라우팅 ─▶ navigate_toc ─▶ read_section ─▶ follow_refs ─▶ 답변 + 인용
      │
      ▼
backend/app.py   Flask, POST /api/chat 이벤트를 SSE로 중계
      │
      ▼
frontend/        스트리밍 답변, 에이전트 궤적, 토큰·비용 패널, 클릭 가능한 인용
```

### 에이전트 도구

| 도구 | 하는 일 |
|:--|:--|
| `navigate_toc(query)` | 섹션 인덱스를 의미 검색해 후보 섹션의 번호, 제목, 미리보기를 돌려줌 |
| `read_section(id)` | 섹션 하나의 전문(최대 18,000자)과 그 섹션이 인용한 상호참조 목록 |
| `follow_refs(id)` | 그 섹션이 참조하는 섹션들을 한 번에 가져옴 |

답변은 실제로 읽은 섹션에만 `[1]`, `[2]` 번호를 달고, 프런트엔드가 출처로 보여 줍니다.

## 비용을 줄인 방법

**Adaptive RAG 라우팅.** 인사 한 마디에 6단계 에이전트 루프를 돌릴 필요는 없습니다. Haiku 모델이 먼저 질문 난이도를 한 글자로 분류하고, 그 티어만큼만 예산을 씁니다. 분류가 애매하면 C로 보냅니다.

| 티어 | 질문 유형 | 예산 |
|:--:|:--|:--|
| A | 인사, 범위 밖 질문 | 검색 없이 바로 답변 |
| B | 한 섹션으로 끝나는 사실 질문 | 최대 2회 반복, `follow_refs` 제외 |
| C | 여러 섹션, 상호참조가 필요한 질문 | 최대 6회 반복, 도구 전체 |

**프롬프트 캐싱.** ReAct 루프는 반복할 때마다 이미 읽은 섹션 전문까지 포함한 대화 전체를 다시 보냅니다. `_cache_last()`가 캐시 경계를 매번 최신 메시지로 옮겨, 반복되는 큰 섹션 텍스트를 캐시 읽기(약 0.1배 가격)로 처리합니다. 화면에는 `⚡ cached N tok`로 절감량이 나옵니다.

## 해결한 문제: 답이 6개 섹션에 흩어진 질문

> "1급 항공 신체검사 증명서의 결격 사유가 되는 의학적 조건은?"

답은 §67.103(눈)부터 §67.113(일반)까지 6개 섹션에 나뉘어 있습니다. 그런데 `navigate_toc` 상위 6개에는 그중 2~3개만 걸렸습니다. 제목이 똑같은 2급·3급 조항(§67.2xx, §67.3xx)이 자리를 차지했기 때문입니다. 에이전트는 세 번 재검색하다 예산을 다 쓰고 답 없이 끝났습니다.

검토한 방법은 세 가지였습니다.

| 방법 | 장점 | 단점 |
|:--|:--|:--|
| 예산이 끝나면 읽은 것으로 강제 답변 | 싸고, 무응답이 사라짐 | 빠진 섹션은 그대로 빠짐 |
| **번호 블록 확장** | 커버리지와 정밀도를 같이 해결, 비용이 선형 | 번호 구조를 알아야 하고 크기 상한이 필요 |
| 실패하면 예산을 2, 4, 8, 16으로 늘려 재시도 | 구현이 단순 | 비용이 지수적으로 늘고, 왜 놓쳤는지는 그대로 |

CFR 번호에는 구조가 들어 있습니다. §67.**1**xx는 1급, §67.**2**xx는 2급입니다. 검색 결과가 작은 번호 블록 하나에 몰리면 그 블록 전체를 가져오고 다른 급수는 뺐습니다. 블록이 14개 이하일 때만 적용해서 Part 91처럼 큰 서브파트를 통째로 쓸어 오지는 않습니다. 번호 블록 확장을 해결책으로 쓰고, 강제 답변은 안전망으로 남겼습니다. 나머지 질문 4개에서 회귀가 없는 것도 확인했습니다.

| | 이전 | 강제 답변만 | 블록 확장 (최종) |
|:--|:--:|:--:|:--:|
| 결과 | 답 없음 | 불완전 (5/6) | **완전 (6/6)** |
| 인용 섹션 | 0 | 5 | **6** |
| 비용 | 약 $0.036 | 약 $0.080 | **약 $0.057** |

블록 확장을 넣은 뒤로 에이전트가 헤매지 않아서, 불완전한 답을 낸 경우보다 비용이 오히려 적었습니다.

## 화면에서 볼 수 있는 것

- 토큰이 도착하는 대로 답변을 그립니다(SSE `delta`). 도구 호출로 끝난 턴의 중간 텍스트는 `reset_answer`로 지워 최종 답만 남깁니다.
- 라우팅 티어, 도구 호출마다의 인자, 실행 시간, 결과 토큰 수를 단계별 궤적으로 보여 줍니다.
- 답변마다 input/output 토큰, 캐시 읽기·쓰기, 비용을 표시합니다.
- 인용 번호를 누르면 해당 출처로 이동해 강조하고, eCFR 섹션 링크와 govinfo 원본 PDF 링크를 함께 줍니다.
- 줄 끝 하이픈 분절, 페이지 푸터 같은 PDF 잡음을 정리하고 `(a)`, `(b)`, `(1)` 단위로 문단을 나눠 보여 줍니다.

## 실행 가이드

처음 받는 사람이 그대로 따라 할 수 있게 단계마다 실제 실행 화면을 붙였습니다. 화면은 Ubuntu에서 Python 3.11, Node 22로 실제로 실행해서 찍었습니다. 답변 생성에는 Anthropic API 키가 필요한데, 캡처는 키 없이(예시 값 그대로) 진행했습니다. 그래서 키가 있어야 나오는 답변 화면은 글로만 설명합니다.

### 준비물

| 도구 | 확인 명령 | 비고 |
|:--|:--|:--|
| Git | `git --version` | |
| Python 3.11 | `python3.11 --version` | macOS: `brew install python@3.11`, Ubuntu: `sudo apt install python3.11 python3.11-venv` |
| Node.js, npm | `node -v`, `npm -v` | 프런트엔드(Vite) 실행용. 캡처 환경은 Node 22 |
| Anthropic API 키 | | [console.anthropic.com](https://console.anthropic.com)에 로그인해 **API Keys**에서 **Create Key**. 사용량만큼 요금이 나갑니다. |

디스크 여유 공간도 넉넉히 잡아 둡니다. `sentence-transformers`가 PyTorch를 함께 설치하고, 임베딩 모델(약 470MB)도 처음 한 번 내려받습니다.

### 1단계. 코드 받기

```bash
git clone https://github.com/duckgii/rag_starter.git
cd rag_starter
```

기본 브랜치가 `feat/react-toc-retrieval`이라서 따로 브랜치를 바꿀 필요는 없습니다. `ls`로 보면 아래 파일들이 있습니다.

| clone | 폴더 구성 |
|:--:|:--:|
| <img src="docs/images/01-clone.png" width="420" alt="git clone"> | <img src="docs/images/02-ls.png" width="420" alt="ls 결과"> |

### 2단계. 가상환경 만들기

```bash
python3.11 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python --version
```

<img src="docs/images/03-venv.png" width="640" alt="가상환경 생성">

이후 명령은 모두 이 가상환경이 켜진 터미널에서 실행합니다.

### 3단계. 파이썬 패키지 설치

```bash
pip install -r backend/requirements.txt
```

마지막에 `Successfully installed ...`가 나오면 끝입니다. 리눅스에서는 PyTorch와 함께 `nvidia-*` 패키지까지 받아서 시간이 꽤 걸립니다. 맨 아래 pip 업그레이드 안내는 무시해도 됩니다.

<img src="docs/images/04-pip.png" width="720" alt="pip install 결과">

### 4단계. API 키 넣기

```bash
cp .env.example .env
```

복사한 직후의 `.env`에는 예시 값이 들어 있습니다.

<img src="docs/images/05-env.png" width="640" alt=".env 예시 값">

편집기로 `.env`를 열어 예시 값을 발급받은 키로 바꿉니다. 이 파일은 `.gitignore`에 들어 있어서 커밋되지 않습니다.

```env
ANTHROPIC_API_KEY=sk-ant-...발급받은_키
```

### 5단계. 인덱스 만들기

```bash
python indexer.py
```

`documents/`에 있는 14 CFR PDF 6개를 읽어 청크 인덱스(`index.pkl`)와 섹션 인덱스(`sections.pkl`)를 만듭니다. 캡처 환경에서는 218초(약 4분)가 걸렸습니다.

<img src="docs/images/06-indexer.png" width="720" alt="indexer.py 실행 결과">

- 처음에 나오는 `fontTools is required ...` 경고는 PDF 글꼴 관련 안내라서 인덱싱 결과에는 영향이 없습니다. 실제 출력에서는 같은 경고가 수백 줄 이어져서 위 화면에서는 줄였습니다.
- `HF_TOKEN` 경고도 무시해도 됩니다. 토큰 없이도 모델을 내려받습니다.
- 마지막 두 줄 `✓ Indexed 5646 chunks`, `✓ Indexed 2076 sections`가 보이면 성공입니다.

```bash
ls -lh *.pkl
```

<img src="docs/images/07-pkl.png" width="640" alt="pkl 파일 확인">

### 6단계. 백엔드 실행 (터미널 1)

```bash
cd backend
python app.py
```

`Running on http://127.0.0.1:5000`이 나오면 됩니다. 이 터미널은 켜 둡니다.

<img src="docs/images/08-backend.png" width="720" alt="Flask 백엔드 실행">

### 7단계. 프런트엔드 실행 (터미널 2)

새 터미널을 열고 저장소 폴더로 이동한 뒤 실행합니다.

```bash
cd frontend
npm install
npm run dev
```

| npm install | npm run dev |
|:--:|:--:|
| <img src="docs/images/09-npm-install.png" width="420" alt="npm install"> | <img src="docs/images/10-frontend.png" width="420" alt="vite 실행"> |

`Local: http://localhost:5173/`이 보이면 브라우저에서 그 주소를 엽니다. 프런트엔드는 `/api` 요청을 백엔드(`127.0.0.1:5000`)로 넘겨 주므로 두 터미널이 모두 켜져 있어야 합니다.

### 8단계. 첫 화면

왼쪽은 채팅 창, 오른쪽은 예시 질문 5개입니다. 예시 질문을 누르면 바로 그 질문이 전송됩니다.

<img src="docs/images/11-first-screen.png" width="820" alt="첫 화면">

### 9단계. 질문하기

입력창에 질문을 쓰고 **Send**를 누르거나, 오른쪽 예시 질문을 누릅니다.

| 질문 입력 | 예시 질문 클릭 |
|:--:|:--:|
| <img src="docs/images/12-typed.png" width="420" alt="질문 입력"> | <img src="docs/images/14-example.png" width="420" alt="예시 질문 클릭"> |

키가 맞게 들어가 있으면 `🧭 Routing the question…` 다음에 단계별 상태(섹션 검색, 섹션 읽기, 상호참조 따라가기, 답변 작성)가 바뀌어 나오고, 답변이 실시간으로 써집니다. 답변 아래에는 티어 배지(A/B/C), 도구 호출 목록, 토큰·캐시 사용량, 클릭할 수 있는 인용 출처가 붙습니다.

### 10단계. 화면 폭에 따른 배치

창이 좁으면 예시 질문이 채팅 창 위로 올라갑니다.

| 폭 900px | 휴대폰 폭 390px |
|:--:|:--:|
| <img src="docs/images/15-narrow.png" width="420" alt="좁은 화면"> | <img src="docs/images/15b-mobile.png" width="260" alt="휴대폰 화면"> |

### 자주 나는 문제

**`🧭 Routing the question…`에서 멈추고 답이 안 나옴**

`.env`의 키가 예시 값 그대로이거나 잘못된 경우입니다. 이때 화면에는 오류 메시지가 따로 뜨지 않고 아래처럼 상태 표시에서 멈춥니다.

<img src="docs/images/13-no-key.png" width="820" alt="키가 없을 때 멈춘 화면">

백엔드 터미널(터미널 1)을 보면 `AuthenticationError: Error code: 401 ... invalid x-api-key`가 찍혀 있습니다. `.env`에 올바른 키를 넣고 `python app.py`를 다시 실행합니다.

<img src="docs/images/16-backend-401.png" width="720" alt="401 인증 오류 로그">

## 더 보기

- [PROJECT_OVERVIEW.md](./PROJECT_OVERVIEW.md) 전체 구조, SSE 이벤트 프로토콜, 설정값
- [PRESENTATION_KR.md](./PRESENTATION_KR.md) / [PRESENTATION_EN.md](./PRESENTATION_EN.md) 발표 스크립트
