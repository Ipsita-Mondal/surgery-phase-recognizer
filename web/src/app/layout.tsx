import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import SiteHeader from "@/components/SiteHeader";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Surgery Phase Recognizer",
  description: "Comparing EndoNet and ResNet-50 + LSTM for surgical phase recognition from laparoscopic video.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">
        <SiteHeader />
        <main className="mx-auto w-full max-w-5xl flex-1 space-y-8 px-6 py-8">{children}</main>
        <footer className="border-t border-black/10 px-6 py-6 text-center text-xs opacity-60 dark:border-white/15">
          Research prototype. Not a medical device and not for clinical use.
        </footer>
      </body>
    </html>
  );
}
