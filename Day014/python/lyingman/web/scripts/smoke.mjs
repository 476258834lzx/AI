import { chromium } from 'playwright';

const baseURL = process.env.LYINGMAN_WEB_URL || 'http://127.0.0.1:8092/app';
const browser = await chromium.launch({ headless: true });

async function runDesktopSmoke() {
  const page = await browser.newPage({ viewport: { width: 1440, height: 950 } });
  await page.goto(baseURL, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: '观战模式' }).click();
  await page.getByRole('button', { name: '开始新局' }).click();
  await page.locator('.status').filter({ hasText: '观战模式已创建。' }).waitFor({ timeout: 15000 });
  await page.locator('.seat').filter({ hasText: '风格：' }).first().waitFor({ timeout: 15000 });
  await page.getByRole('button', { name: '观战推进 10 步' }).click();
  await page.getByText(/自动推进|LLM\/vLLM 不可用/).waitFor({ timeout: 240000 });
  await page.getByRole('button', { name: 'AI决策', exact: true }).click();
  await page.getByRole('button', { name: '复盘', exact: true }).click();
  await page.getByRole('button', { name: '加载复盘快照' }).waitFor({ timeout: 15000 });
  const seats = await page.locator('.seat').count();
  if (seats < 5) throw new Error(`expected at least 5 seats, got ${seats}`);
  await page.screenshot({ path: '/tmp/lyingman-react-desktop.png', fullPage: true });
  await page.close();
}

async function runMobileSmoke() {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, isMobile: true });
  await page.goto(baseURL, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: '游玩模式' }).waitFor({ timeout: 15000 });
  await page.getByRole('button', { name: '开始新局' }).waitFor({ timeout: 15000 });
  const shellVisible = await page.locator('.appShell').isVisible();
  if (!shellVisible) throw new Error('React app shell is not visible on mobile viewport');
  await page.screenshot({ path: '/tmp/lyingman-react-mobile.png', fullPage: true });
  await page.close();
}

try {
  await runDesktopSmoke();
  await runMobileSmoke();
  console.log(JSON.stringify({ ok: true, baseURL, screenshots: ['/tmp/lyingman-react-desktop.png', '/tmp/lyingman-react-mobile.png'] }));
} finally {
  await browser.close();
}
