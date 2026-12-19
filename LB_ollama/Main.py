# Лабораторна робота: Generative AI, робота з локальними мовними моделями через Ollama
#
# Перед запуском:
#   1. Встановити Ollama: https://ollama.com/download
#   2. Встановити бібліотеку:  pip install ollama
#   3. Завантажити дві моделі:
#        ollama pull gemma3:4b
#        ollama pull qwen3-vl:2b-instruct
#   4. Покласти поруч зі скриптом картинку image.jpg (якщо її немає, скрипт створить тестову)
#
# Запуск:  python ollama_lab.py
# Результат: для кожної моделі створюється текстовий файл results_<назва моделі>.txt

import os
import time
from ollama import chat, generate

# дві моделі, які порівнюємо (обидві вміють працювати і з текстом, і з картинками)
MODELS = ['gemma3:4b', 'qwen3-vl:2b-instruct']

# картинка для завдання з мультимодальними даними
IMAGE_PATH = 'image.jpg'


def make_test_image(path):
    # створює просту картинку, якщо своєї немає: синє небо, сонце, зелена трава, будинок
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (400, 300), 'skyblue')
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 220, 400, 300], fill='green')
    draw.ellipse([300, 30, 360, 90], fill='yellow')
    draw.rectangle([120, 140, 240, 230], fill='brown')
    draw.polygon([(110, 140), (180, 80), (250, 140)], fill='red')
    img.save(path)


def speed_info(response, seconds):
    # час відповіді і швидкість генерації (токенів за секунду)
    tokens = response.eval_count or 0
    eval_sec = (response.eval_duration or 0) / 1e9
    tps = tokens / eval_sec if eval_sec > 0 else 0
    return f'[час: {seconds:.1f} с, токенів у відповіді: {tokens}, швидкість: {tps:.1f} токенів/с]'


def chat_bot(model, out):
    # Завдання a. Чат-бот.
    # Модель отримує всю історію розмови, тому пам'ятає попередні повідомлення.
    out.write('=== a. Чат-бот ===\n\n')
    questions = [
        'Привіт! Мене звати Олена, я студентка. Порадь, з чого почати вивчення Python?',
        'Яку першу програму мені краще написати?',
        'Як мене звати?',   # перевірка, чи модель пам'ятає попередні повідомлення
    ]
    messages = []
    for question in questions:
        messages.append({'role': 'user', 'content': question})
        start = time.time()
        response = chat(model=model, messages=messages)
        seconds = time.time() - start
        answer = response.message.content
        messages.append({'role': 'assistant', 'content': answer})

        print(f'  користувач: {question}')
        out.write(f'Користувач: {question}\n')
        out.write(f'Модель: {answer}\n')
        out.write(speed_info(response, seconds) + '\n\n')


def text_generation(model, out):
    # Завдання b. Генерація тексту за одним запитом (без історії розмови).
    out.write('=== b. Генерація тексту ===\n\n')
    prompts = [
        'Чому небо блакитне? Поясни коротко, 3-4 речення.',
        'Напиши короткий вірш (4 рядки) про машинне навчання.',
    ]
    for prompt in prompts:
        start = time.time()
        response = generate(model=model, prompt=prompt)
        seconds = time.time() - start

        print(f'  запит: {prompt}')
        out.write(f'Запит: {prompt}\n')
        out.write(f'Відповідь: {response.response}\n')
        out.write(speed_info(response, seconds) + '\n\n')


def multimodal(model, out):
    # Завдання c. Мультимодальні дані: модель отримує картинку і текстове питання до неї.
    out.write('=== c. Мультимодальні дані (картинка + текст) ===\n\n')
    question = 'Що зображено на цій картинці? Опиши коротко.'
    start = time.time()
    response = chat(
        model=model,
        messages=[{'role': 'user', 'content': question, 'images': [IMAGE_PATH]}],
    )
    seconds = time.time() - start

    print(f'  картинка: {IMAGE_PATH}')
    out.write(f'Картинка: {IMAGE_PATH}\n')
    out.write(f'Запит: {question}\n')
    out.write(f'Відповідь: {response.message.content}\n')
    out.write(speed_info(response, seconds) + '\n\n')


def main():
    if not os.path.exists(IMAGE_PATH):
        print(f'Файл {IMAGE_PATH} не знайдено, створюю тестову картинку')
        make_test_image(IMAGE_PATH)

    for model in MODELS:
        print(f'\nМодель {model}')
        file_name = 'results_' + model.replace(':', '_') + '.txt'
        with open(file_name, 'w', encoding='utf-8') as out:
            out.write(f'Модель: {model}\n\n')
            chat_bot(model, out)
            text_generation(model, out)
            multimodal(model, out)
        print(f'Результати збережено у {file_name}')


if __name__ == '__main__':
    main()