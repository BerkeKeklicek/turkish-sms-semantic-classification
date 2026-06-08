import { useEffect, useState } from "react";

const examples = [
  "Canlı bahis bonusu kazandınız. Hemen giriş yapın, fırsatı kaçırmayın!",
  "Güvenlik kodunuz 482193. Bu kodu kimseyle paylaşmayınız.",
  "Siparişiniz kargoya verilmiştir. Takip numaranız 123456789.",
  "Değerli müşterimiz, hesabınızda şüpheli işlem tespit edilmiştir.",
];

const defaultMetricCards = [
  { label: "Spam/Ham Accuracy", value: "93.92%" },
  { label: "Spam/Ham F1", value: "93.92%" },
  { label: "Kategori Accuracy", value: "98.04%" },
  { label: "Kategori F1", value: "98.04%" },
];

function metricPercent(value) {
  if (typeof value !== "number") return "-";
  return `${(value * 100).toFixed(2)}%`;
}

function buildMetricCards(data) {
  const spam = data?.results?.spam_label?.metrics;
  const category = data?.results?.category_6?.metrics;

  if (!spam || !category) return defaultMetricCards;

  return [
    { label: "Spam/Ham Accuracy", value: metricPercent(spam.accuracy) },
    { label: "Spam/Ham F1", value: metricPercent(spam.weighted_f1) },
    { label: "Kategori Accuracy", value: metricPercent(category.accuracy) },
    { label: "Kategori F1", value: metricPercent(category.weighted_f1) },
  ];
}

function percent(value) {
  return `${Math.round((value || 0) * 100)}%`;
}

function ScoreBar({ item }) {
  return (
    <div className="score-row">
      <div className="score-meta">
        <span>{item.display_label}</span>
        <strong>{percent(item.score)}</strong>
      </div>
      <div className="score-track">
        <span style={{ width: percent(item.score) }} />
      </div>
    </div>
  );
}

function App() {
  const [message, setMessage] = useState(examples[0]);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("Bağlantı kontrol ediliyor");
  const [metricCards, setMetricCards] = useState(defaultMetricCards);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;

    fetch("/api/health")
      .then((response) => response.json())
      .then((data) => {
        if (!alive) return;
        setStatus(data.models === "ready" ? "API ve modeller hazır" : "Model bekleniyor");
      })
      .catch(() => {
        if (!alive) return;
        setStatus("API kapalı");
      });

    fetch("/api/metrics")
      .then((response) => response.json())
      .then((data) => {
        if (!alive) return;
        setMetricCards(buildMetricCards(data));
      })
      .catch(() => {
        if (!alive) return;
        setMetricCards(defaultMetricCards);
      });

    return () => {
      alive = false;
    };
  }, []);

  async function handleSubmit(event) {
    event.preventDefault();
    setError("");
    setResult(null);

    const cleanMessage = message.trim();
    if (!cleanMessage) {
      setError("Tahmin için önce bir mesaj gir.");
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: cleanMessage }),
      });

      if (!response.ok) {
        throw new Error("Tahmin alınamadı. FastAPI servisinin açık olduğundan emin ol.");
      }

      setResult(await response.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const resultTone = result?.is_spam ? "danger" : "safe";

  return (
    <main className="app-shell">
      <section className="hero">
        <div className="hero-copy">
          <p className="eyebrow">Türkçe mesaj sınıflandırma paneli</p>
          <h1>Spam Radar</h1>
          <p className="hero-text">
            Mesajı gir, model spam/ham kararını ve 6 ana kategoriden hangisine
            düştüğünü anında göstersin.
          </p>
          <div className="status-pill">
            <span className={status.includes("hazır") ? "dot online" : "dot"} />
            {status}
          </div>
        </div>

        <div className="metric-grid" aria-label="Model metrikleri">
          {metricCards.map((card) => (
            <article className="metric-card" key={card.label}>
              <span>{card.label}</span>
              <strong>{card.value}</strong>
            </article>
          ))}
        </div>
      </section>

      <section className="workspace">
        <form className="message-card" onSubmit={handleSubmit}>
          <div className="card-header">
            <div>
              <p className="section-kicker">Mesaj analizi</p>
              <h2>Test mesajını yaz</h2>
            </div>
            <button className="ghost-button" type="button" onClick={() => setMessage("")}>
              Temizle
            </button>
          </div>

          <textarea
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            placeholder="Örn: Güvenlik kodunuz 123456..."
            rows={8}
          />

          <div className="example-list">
            {examples.map((example) => (
              <button type="button" key={example} onClick={() => setMessage(example)}>
                {example.slice(0, 42)}...
              </button>
            ))}
          </div>

          {error && <p className="error-box">{error}</p>}

          <button className="primary-button" type="submit" disabled={loading}>
            {loading ? "Analiz ediliyor..." : "Mesajı analiz et"}
          </button>
        </form>

        <aside className={`result-card ${result ? resultTone : ""}`}>
          {!result ? (
            <div className="empty-state">
              <span className="radar-orb" />
              <h2>Sonuç burada görünecek</h2>
              <p>
                Model, mesajı hem spam/ham hem de kategori açısından aynı anda
                değerlendirir.
              </p>
            </div>
          ) : (
            <>
              <div className="verdict">
                <p className="section-kicker">Model kararı</p>
                <h2>{result.label_display}</h2>
                <span>{percent(result.confidence)} güven skoru</span>
              </div>

              <div className="category-badge">
                <span>Kategori</span>
                <strong>{result.category_display}</strong>
              </div>

              <div className="score-panel">
                <h3>Spam/Ham skorları</h3>
                {result.label_scores.map((item) => (
                  <ScoreBar item={item} key={item.label} />
                ))}
              </div>

              <div className="score-panel">
                <h3>Kategori skorları</h3>
                {result.category_scores.slice(0, 6).map((item) => (
                  <ScoreBar item={item} key={item.label} />
                ))}
              </div>
            </>
          )}
        </aside>
      </section>
    </main>
  );
}

export default App;
