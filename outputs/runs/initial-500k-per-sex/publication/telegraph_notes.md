# Подготовка к Telegraph

Локальный HTML сохраняет формулы как SVG и диаграммы как PNG. JSON-шаблон `telegraph_content_template.json` содержит структуру content для Telegraph; уравнения переданы как PNG. В документированном API `createPage` принимает DOM-подобные узлы с `img src`; загрузка файлов не описана как отдельный API-метод. Перед публикацией замените `REPLACE_WITH_PUBLIC_IMAGE_URL` на публичные HTTPS-адреса изображений.

Описание API: https://telegra.ph/api

Внешняя публикация не выполнялась. Числа и подписи сформированы из `generation_summary.csv`.
