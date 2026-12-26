import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "F1 In-Race Winner Prediction",
  description:
    "Predict the eventual race winner using tuned machine learning models across multiple race checkpoints.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
