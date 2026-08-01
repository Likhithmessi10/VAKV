/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        dark: {
          900: "#0b0f19",
          800: "#111827",
          700: "#1f293d",
          600: "#374151"
        },
        brand: {
          500: "#6366f1",
          600: "#4f46e5",
          700: "#4338ca"
        },
        gpu: "#3b82f6",
        host: "#10b981",
        nvme: "#8b5cf6",
        evicted: "#ef4444"
      }
    },
  },
  plugins: [],
}
