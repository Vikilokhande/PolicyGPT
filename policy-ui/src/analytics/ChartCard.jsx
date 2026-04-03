export default function ChartCard({ title, subtitle, children }) {
  return (
    <section className="chartCard">
      <div className="sectionHeading">
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
      </div>
      {children}
    </section>
  );
}
