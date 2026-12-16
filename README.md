# Intelligent Monitoring System: From Raw Data to Decision

مشروع جماعي لمقرر **CSC4104 – Numerical Methods** (جامعة أسيوط – كلية العلوم – قسم الرياضيات).
أداة Python تأخذ قراءات خام لاستهلاك الطاقة `P(t)` بوحدة **kW** ودرجة حرارة التبريد `T(t)` بوحدة **°C**، وتمرّرها عبر سبع وحدات حسابية لتصل إلى قرارات هندسية مدعومة بالأرقام.

> **ملاحظة صريحة عن البيانات:** البيانات في هذا المشروع **مولَّدة بسكربت Python** (`data/generate_data.py`) وليست قياسات من سيرفر حقيقي، وهذا أحد المصادر المسموحة في الـ Brief. وبارامترات سيناريو التبريد (`T0`, `T_amb`, `k`, `T_safe`) **افتراضات** معرّفة في `monitoring/config.py`. كل النتائج أدناه تخص هذه البيانات وهذه الافتراضات.

## 1. Project Overview

- **المشكلة:** القراءات الخام فيها ضوضاء وقيم ناقصة وأخطاء قياس، والقرار التشغيلي (هل نثق بالقراءة؟ ما الطاقة المستهلكة؟ متى يبرد النظام تحت الحد الآمن؟) يحتاج أرقاماً مع تقدير لدقتها.
- **الهدف الهندسي:** تحويل البيانات الخام إلى معلومات ثم إلى قرار، مع ذكر الخطأ وحدود الطريقة لكل نتيجة.
- **دور Numerical Methods:** قياس الخطأ، تقدير القيم الناقصة، استخراج الاتجاه، إيجاد لحظة بلوغ الحد، تقدير معدل التغير والطاقة المتراكمة، ومحاكاة التبريد.

## 2. Project Features (الوحدات السبع)

| # | الوحدة | الملف | الدوال | الدور |
|---|--------|-------|--------|-------|
| 1 | Error Report | `monitoring/error_analysis.py` | `report_error` | Absolute / Relative / Percentage error وقرار القبول مقابل tolerance |
| 2 | Linear Interpolation | `monitoring/interpolation.py` | `interpolate` | تقدير قيمة ناقصة (interpolation) وتمييزها عن extrapolation، ورفض x مكرر |
| 3 | Least Squares | `monitoring/least_squares.py` | `line_fit` | خط الاتجاه `P = a + b t` مع residuals و SSE |
| 4 | Root Finding | `monitoring/root_finding.py` | `bisection`, `newton` | زمن بلوغ `T(t) = T_safe`، ورفض فاصل بلا تغيير إشارة |
| 5 | Finite Differences | `monitoring/finite_differences.py` | `forward_diff`, `backward_diff`, `central_diff`, `second_central_diff` | معدل التغير، ورفض `h <= 0` |
| 6 | Numerical Integration | `monitoring/integration.py` | `trapz`, `simpson` | الطاقة بوحدة kWh، ورفض عدد فترات فردي مع Simpson |
| 7 | ODE Solvers | `monitoring/ode_solvers.py` | `euler_solve`, `rk4_solve` | محاكاة التبريد عند `h = 0.5` و `h = 0.1` |

الطرق مبرمجة يدوياً. نستخدم NumPy للعمليات المتجهية ولـ least squares فقط، ولا نستخدم `scipy.integrate` ولا `odeint`.

## 3. Project Structure

```
csc4104/
├── main.py                    # يشغّل كل الوحدات ويطبع النتائج ويحفظ results/results.json
├── generate_plots.py          # يرسم الأشكال الأربعة (PNG + PDF, 300 DPI) داخل plots/
├── requirements.txt
├── README.md
├── data/
│   ├── generate_data.py       # يولّد البيانات (seed ثابت)
│   ├── server_data.csv        # النسخة الأصلية: time_h, power_kW, temp_C (فيها خلية فارغة)
│   └── ground_truth.csv       # قيم بلا ضوضاء للمقارنة والتحقق فقط
├── monitoring/
│   ├── config.py              # الثوابت والافتراضات
│   ├── scenario.py            # نموذج التبريد وحله المضبوط، ونموذج القدرة المولِّد للبيانات
│   ├── data_io.py             # قراءة البيانات والتحقق منها وملء القيم الناقصة
│   ├── error_analysis.py  interpolation.py  least_squares.py  root_finding.py
│   ├── finite_differences.py  integration.py  ode_solvers.py
│   └── analysis.py            # يجمع نتائج كل الوحدات (تستخدمه main و generate_plots)
├── tests/
│   ├── test_modules.py        # اختبارات الوحدات (طبيعية وحدّية وخاطئة)
│   └── test_pipeline.py       # اختبارات التكامل وتشغيل main
├── plots/                     # الرسوم الناتجة
└── results/results.json       # الأرقام التي يعتمد عليها التقرير والعرض
```

## 4. Installation

يتطلب Python 3.9 أو أحدث.

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## 5. Running the Project

```bash
python data/generate_data.py   # اختياري: الملفات موجودة، وإعادة التوليد تعطي نفس البيانات (seed = 42)
python main.py                 # النتائج على الشاشة + results/results.json
python generate_plots.py       # الرسوم داخل plots/
```

## 6. Testing

```bash
pytest -v
```

الاختبارات تتحقق من الحسابات اليدوية في المحاضرات (π، `x²`، 9.5 kWh، `e^0.1`)، ومن الحالات الحدّية (مرجع صفري، `h = 0`، فاصل بلا تغيير إشارة، عدد فترات فردي، `Euler` غير المستقر عند `h` كبيرة)، والحالات الجماعية الخمس في الـ Brief. نجاح التنفيذ لا يكفي دليلاً على صحة الرياضيات، لذلك كل اختبار يقارن بقيمة متوقعة محسوبة يدوياً أو بحل مضبوط.

## 7. Team Responsibilities

| العضو | الوحدة | المخرج | المحاضرة |
|-------|--------|--------|----------|
| A | Error Analysis | `report_error` + data card | 1 |
| B | Linear Interpolation | `interpolate` | 3 |
| C | Least Squares | `line_fit` | 4 |
| D | Root Finding | `bisection`, `newton` | 5 |
| E | Finite Differences | الفروق الأمامية والخلفية والمركزية والمشتقة الثانية | 6 |
| F | Numerical Integration | `trapz`, `simpson` | 7 |
| G | Euler Method | `euler_solve` | 8 |
| H | RK4 + التكامل النهائي | `rk4_solve` + `main.py` + الاختبارات + README + القرار الهندسي | 8 + عام |

> الـ Brief يسند الدالتين `euler_solve` و`rk4_solve` إلى العضو G، ويسند `main` والاختبارات والـ README إلى H. وزّعنا ODE هنا بين G (Euler) و H (RK4) لتوافق صفحات التقرير والعرض. عدّلوا الجدول إن اتفق الفريق على غير ذلك.

## 8. Expected Outputs

- **`python main.py`:** ملخص لكل وحدة (A–H)، مثل: قراءة بخطأ 4.000% مقبولة عند تفاوت 5%، وطاقة 0–24 h بقيمة 1671.295 kWh بـ Simpson، وزمن بلوغ 35 °C عند 1.4514 h.
- **`results/results.json`:** كل الأرقام.
- **`plots/`:**
  - `plot1_data_interpolation_least_squares.png/.pdf`
  - `plot2_root_finding_convergence.png/.pdf`
  - `plot3_finite_difference_error.png/.pdf`
  - `plot4_ode_cooling_comparison.png/.pdf`

## 9. Technologies Used

Python، NumPy، Matplotlib، Pytest. (لم نستخدم Pandas، فالقراءة تتم بمكتبة `csv` القياسية.)

## 10. Future Improvements

- تشغيل الأداة على بيانات حقيقية (`psutil` أو سجل حساس حقيقي) بدل البيانات المولَّدة.
- استخدام نموذج اتجاه أغنى من الخط المستقيم (دورة يومية)، لأن الخط فشل في الـ extrapolation على هذه البيانات.
- تقدير `k` في نموذج التبريد من القياسات بدل افتراضه.
- ODE بخطوة متكيّفة (adaptive step) بدل خطوة ثابتة.
- تخفيف الضوضاء قبل حساب المشتقة، لأن الفروق المحدودة تضخّم الضوضاء.
