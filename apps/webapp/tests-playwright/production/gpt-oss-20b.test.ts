import { expect, test } from '@playwright/test';

test('gpt-oss-20b model page shows the public dashboard panes', async ({ page }) => {
  await page.goto('https://www.neuronpedia.org/gpt-oss-20b');

  await expect(page.getByText('gpt-oss-20b').first()).toBeVisible();
  await expect(page.getByText('Search Explanations')).toBeVisible();
  await expect(page.getByText('Search via Inference')).toBeVisible();
  await expect(page.getByText('Browse')).toBeVisible();
});

test('gpt-oss-20b steer page loads the preset workflow', async ({ page }) => {
  await page.goto('https://www.neuronpedia.org/gpt-oss-20b/steer');

  await expect(page.getByText('Steer Models')).toBeVisible();
  await expect(page.getByText('Jokes and Puns Mode')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Search Features' })).toBeVisible();

  await page.getByRole('button', { name: 'Demo' }).first().click();

  await expect(page.getByText("Hey, I'm steered gpt-oss-20b!")).not.toBeVisible({
    timeout: 60000,
  });
});
