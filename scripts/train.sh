python tools/run.py \
    --tasks captioning \
    --datasets m4c_textcaps \
    --model m4c_captioner \
    --config configs/captioning/m4c_textcaps/m4c_captioner_yolo.yml \
    --device cuda:6 \
    --save_dir save/m4c_captioner \
    training_parameters.data_parallel False