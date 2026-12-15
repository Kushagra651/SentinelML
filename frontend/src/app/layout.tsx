import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SentinelML | Production ML Monitoring, Calibration & Canary Gate",
  description:
    "Self-healing ML monitoring dashboard: OpenML Elec2 temporal drift, delayed-label ECE calibration, and automated shadow/canary rollback.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-cyan-500/30 selection:text-cyan-200">
        {children}
      </body>
    </html>
  );
}
