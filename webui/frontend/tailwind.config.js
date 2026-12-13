/** @type {import('tailwindcss').Config} */
// Colors come from CSS variables (src/styles/tokens.css) so light/dark switch without class churn.
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  darkMode: ['selector', '[data-theme="dark"]'],
  theme: {
    extend: {
      colors: {
        paper: 'var(--paper)', panel: 'var(--panel)', 'panel-2': 'var(--panel-2)', sunk: 'var(--sunk)',
        ink: 'var(--ink)', 'ink-2': 'var(--ink-2)', 'ink-3': 'var(--ink-3)',
        line: 'var(--line)', 'line-2': 'var(--line-2)',
        cher: 'var(--cherenkov)', 'cher-soft': 'var(--cherenkov-soft)', 'on-cher': 'var(--on-cherenkov)',
        ok: 'var(--ok)', warn: 'var(--warn)', bad: 'var(--bad)',
        'ok-soft': 'var(--ok-soft)', 'warn-soft': 'var(--warn-soft)', 'bad-soft': 'var(--bad-soft)',
      },
      fontFamily: { ui: 'var(--font-ui)', code: 'var(--font-code)' },
      fontSize: { '2xs': ['11.5px', '16px'], xs: ['12.5px', '17px'], sm: ['14px', '20px'], md: ['16.8px', '24px'], lg: ['20.2px', '27px'], xl: ['24.2px', '30px'] },
      borderRadius: { s: 'var(--radius-s)', m: 'var(--radius-m)', l: 'var(--radius-l)' },
      boxShadow: { 1: 'var(--shadow-1)', 2: 'var(--shadow-2)', lift: 'var(--shadow-lift)' },
    },
  },
  plugins: [],
}
