import "./globals.css";

export const metadata = {
  title: "Insurance Quote Calculator",
  description: "Tweedie + freq/sev pricing with p95 tail",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
