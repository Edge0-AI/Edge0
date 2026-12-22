import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it } from 'vitest';
import { Models } from './pages/Models';
import { LoadingBanner } from './loading-banner';
import { LangProvider, resolveLang, translate } from './i18n';

it('follows the system language only when the setting asks it to', () => {
  expect(resolveLang('system', 'ru-RU')).toBe('ru');
  expect(resolveLang('system', 'ru')).toBe('ru');
  expect(resolveLang('system', 'en-US')).toBe('en');
  expect(resolveLang('system', undefined)).toBe('en');
  expect(resolveLang('en', 'ru-RU')).toBe('en');   // an explicit choice beats the system language
  expect(resolveLang('ru', 'en-US')).toBe('ru');
});

it('fills placeholders and leaves an unknown one empty rather than printing braces', () => {
  expect(translate('en', 'chat.emptyBody', { model: 'edge0_145b', device: 'Metal' }))
    .toBe('edge0_145b is loaded and running locally on Metal.');
  expect(translate('ru', 'chat.emptyBody', { model: 'edge0_145b', device: 'Metal' }))
    .toBe('edge0_145b загружена и работает локально на Metal.');
  expect(translate('en', 'chat.emptyBody', { model: 'm' })).not.toContain('{device}');
});

it('renders a component in Russian under the provider, and in English without it', () => {
  const noop = () => {};
  const banner = () => createElement(LoadingBanner, { unloading: true, cancel: noop });
  expect(renderToStaticMarkup(createElement(LangProvider, { lang: 'ru' }, banner()))).toContain('Выгрузка модели…');
  expect(renderToStaticMarkup(banner())).toContain('Unloading model…');   // the context defaults to English
});

it('translates model actions and the removal guard while preserving model identifiers', () => {
  const noop = () => {};
  const html = renderToStaticMarkup(createElement(Models, {
    lang: 'ru', assets: [{ path: '/local/weights', model_id: 'example-7b', ok: true, detail: '' }],
    activePath: '/local/weights', disabled: false, load: noop, unload: noop, chat: noop,
    refresh: noop, add: noop, remove: noop,
  }));
  expect(html).toContain('example-7b');
  expect(html).toContain('/local/weights');
  expect(html).toContain('Открыть чат');
  expect(html).toContain('Сначала выгрузите модель');
  expect(html).not.toContain('Unload');
});
