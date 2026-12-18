#include <AudioToolbox/AudioToolbox.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Power-of-two ring buffer at 48 kHz (~10.9 seconds of mono f32 playback). */
#define VPIO_RING_CAP (1u << 19)
#define VPIO_RING_MASK (VPIO_RING_CAP - 1u)
/* 40 ms jitter cushion at 48 kHz before unmuting after silence. */
#define VPIO_JITTER_FRAMES 1920u
#define VPIO_MAX_IN_FRAMES 8192u

typedef void (*DeskDiveVpioCaptureFn)(void *ctx, const float *samples, uint32_t count);
typedef void (*DeskDiveVpioDrainedFn)(void *ctx);

typedef struct DeskDiveVpio {
    AudioUnit unit;
    void *ctx;
    DeskDiveVpioCaptureFn on_capture;
    DeskDiveVpioDrainedFn on_drained;

    float ring[VPIO_RING_CAP];
    atomic_uint_fast32_t read_pos;
    atomic_uint_fast32_t write_pos;
    atomic_bool buffering;
    atomic_uint_fast32_t buffer_wait_callbacks;
    atomic_bool playing;

    float scratch_in[VPIO_MAX_IN_FRAMES];
} DeskDiveVpio;

static OSStatus vpio_input_cb(
    void *in_ref_con,
    AudioUnitRenderActionFlags *io_action_flags,
    const AudioTimeStamp *in_time_stamp,
    UInt32 in_bus_number,
    UInt32 in_number_frames,
    AudioBufferList *io_data
) {
    (void)io_data;
    DeskDiveVpio *v = (DeskDiveVpio *)in_ref_con;
    UInt32 frames = in_number_frames;
    if (frames > VPIO_MAX_IN_FRAMES) {
        frames = VPIO_MAX_IN_FRAMES;
    }
    AudioBufferList abl;
    abl.mNumberBuffers = 1;
    abl.mBuffers[0].mNumberChannels = 1;
    abl.mBuffers[0].mDataByteSize = frames * (UInt32)sizeof(float);
    abl.mBuffers[0].mData = v->scratch_in;
    OSStatus status = AudioUnitRender(
        v->unit,
        io_action_flags,
        in_time_stamp,
        in_bus_number,
        frames,
        &abl
    );
    if (status == noErr && v->on_capture != NULL && frames > 0) {
        v->on_capture(v->ctx, v->scratch_in, (uint32_t)frames);
    }
    return status;
}

static OSStatus vpio_render_cb(
    void *in_ref_con,
    AudioUnitRenderActionFlags *io_action_flags,
    const AudioTimeStamp *in_time_stamp,
    UInt32 in_bus_number,
    UInt32 in_number_frames,
    AudioBufferList *io_data
) {
    (void)io_action_flags;
    (void)in_time_stamp;
    (void)in_bus_number;
    DeskDiveVpio *v = (DeskDiveVpio *)in_ref_con;
    if (io_data == NULL || io_data->mNumberBuffers == 0) {
        return noErr;
    }
    float *out = (float *)io_data->mBuffers[0].mData;
    uint32_t frames = (uint32_t)in_number_frames;

    uint32_t r = (uint32_t)atomic_load_explicit(&v->read_pos, memory_order_relaxed);
    uint32_t w = (uint32_t)atomic_load_explicit(&v->write_pos, memory_order_acquire);
    uint32_t avail = w - r;

    if (avail == 0) {
        memset(out, 0, frames * sizeof(float));
        atomic_store_explicit(&v->buffering, true, memory_order_relaxed);
        atomic_store_explicit(&v->buffer_wait_callbacks, 0, memory_order_relaxed);
        if (atomic_exchange_explicit(&v->playing, false, memory_order_acq_rel)) {
            if (v->on_drained != NULL) {
                v->on_drained(v->ctx);
            }
        }
        return noErr;
    }

    if (atomic_load_explicit(&v->buffering, memory_order_relaxed)) {
        uint32_t waits = (uint32_t)atomic_fetch_add_explicit(
            &v->buffer_wait_callbacks,
            1,
            memory_order_relaxed
        );
        if (avail < VPIO_JITTER_FRAMES && waits < 3u) {
            memset(out, 0, frames * sizeof(float));
            return noErr;
        }
        atomic_store_explicit(&v->buffering, false, memory_order_relaxed);
        atomic_store_explicit(&v->buffer_wait_callbacks, 0, memory_order_relaxed);
    }

    uint32_t take = avail < frames ? avail : frames;
    uint32_t idx = r & VPIO_RING_MASK;
    uint32_t first = VPIO_RING_CAP - idx;
    if (first > take) {
        first = take;
    }
    memcpy(out, &v->ring[idx], first * sizeof(float));
    if (take > first) {
        memcpy(out + first, &v->ring[0], (take - first) * sizeof(float));
    }
    if (take < frames) {
        memset(out + take, 0, (frames - take) * sizeof(float));
    }
    atomic_store_explicit(&v->read_pos, r + take, memory_order_release);

    if (take == avail) {
        atomic_store_explicit(&v->buffering, true, memory_order_relaxed);
        atomic_store_explicit(&v->buffer_wait_callbacks, 0, memory_order_relaxed);
        if (atomic_exchange_explicit(&v->playing, false, memory_order_acq_rel)) {
            if (v->on_drained != NULL) {
                v->on_drained(v->ctx);
            }
        }
    }
    return noErr;
}

DeskDiveVpio *deskdive_vpio_start(
    void *ctx,
    DeskDiveVpioCaptureFn on_capture,
    DeskDiveVpioDrainedFn on_drained
) {
    AudioComponentDescription desc = {
        .componentType = kAudioUnitType_Output,
        .componentSubType = kAudioUnitSubType_VoiceProcessingIO,
        .componentManufacturer = kAudioUnitManufacturer_Apple,
        .componentFlags = 0,
        .componentFlagsMask = 0,
    };
    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    if (comp == NULL) {
        return NULL;
    }

    DeskDiveVpio *v = (DeskDiveVpio *)calloc(1, sizeof(DeskDiveVpio));
    if (v == NULL) {
        return NULL;
    }
    v->ctx = ctx;
    v->on_capture = on_capture;
    v->on_drained = on_drained;
    atomic_init(&v->read_pos, 0);
    atomic_init(&v->write_pos, 0);
    atomic_init(&v->buffering, true);
    atomic_init(&v->buffer_wait_callbacks, 0);
    atomic_init(&v->playing, false);

    if (AudioComponentInstanceNew(comp, &v->unit) != noErr) {
        free(v);
        return NULL;
    }

    UInt32 one = 1;
    UInt32 zero = 0;
    AudioStreamBasicDescription fmt = {
        .mSampleRate = 48000.0,
        .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
        .mBytesPerPacket = 4,
        .mFramesPerPacket = 1,
        .mBytesPerFrame = 4,
        .mChannelsPerFrame = 1,
        .mBitsPerChannel = 32,
    };

    OSStatus st = AudioUnitSetProperty(
        v->unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &one, sizeof(one)
    );
    if (st == noErr) {
        st = AudioUnitSetProperty(
            v->unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &one, sizeof(one)
        );
    }
    if (st == noErr) {
        st = AudioUnitSetProperty(
            v->unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &fmt, sizeof(fmt)
        );
    }
    if (st == noErr) {
        st = AudioUnitSetProperty(
            v->unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &fmt, sizeof(fmt)
        );
    }
    if (st == noErr) {
        /* Keep Apple hardware AEC + NS + AGC enabled. */
        (void)AudioUnitSetProperty(
            v->unit, kAUVoiceIOProperty_BypassVoiceProcessing, kAudioUnitScope_Global, 0, &zero, sizeof(zero)
        );
    }
    if (st == noErr) {
        AURenderCallbackStruct in_cbs = { .inputProc = vpio_input_cb, .inputProcRefCon = v };
        st = AudioUnitSetProperty(
            v->unit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 1, &in_cbs, sizeof(in_cbs)
        );
    }
    if (st == noErr) {
        AURenderCallbackStruct out_cbs = { .inputProc = vpio_render_cb, .inputProcRefCon = v };
        st = AudioUnitSetProperty(
            v->unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &out_cbs, sizeof(out_cbs)
        );
    }
    if (st == noErr) {
        st = AudioUnitInitialize(v->unit);
    }
    if (st == noErr) {
        st = AudioOutputUnitStart(v->unit);
    }
    if (st != noErr) {
        AudioUnitUninitialize(v->unit);
        AudioComponentInstanceDispose(v->unit);
        free(v);
        return NULL;
    }
    return v;
}

uint32_t deskdive_vpio_write_48k(DeskDiveVpio *v, const float *samples, uint32_t count) {
    if (v == NULL || samples == NULL || count == 0) {
        return 0;
    }
    uint32_t w = (uint32_t)atomic_load_explicit(&v->write_pos, memory_order_relaxed);
    uint32_t r = (uint32_t)atomic_load_explicit(&v->read_pos, memory_order_acquire);
    uint32_t used = w - r;
    uint32_t free_space = (VPIO_RING_CAP - 1u) - used;
    uint32_t put = count < free_space ? count : free_space;
    if (put == 0) {
        return 0;
    }
    uint32_t idx = w & VPIO_RING_MASK;
    uint32_t first = VPIO_RING_CAP - idx;
    if (first > put) {
        first = put;
    }
    memcpy(&v->ring[idx], samples, first * sizeof(float));
    if (put > first) {
        memcpy(&v->ring[0], samples + first, (put - first) * sizeof(float));
    }
    atomic_store_explicit(&v->playing, true, memory_order_release);
    atomic_store_explicit(&v->write_pos, w + put, memory_order_release);
    return put;
}

void deskdive_vpio_flush(DeskDiveVpio *v) {
    if (v == NULL) {
        return;
    }
    uint32_t w = (uint32_t)atomic_load_explicit(&v->write_pos, memory_order_acquire);
    atomic_store_explicit(&v->read_pos, w, memory_order_release);
    atomic_store_explicit(&v->buffering, true, memory_order_relaxed);
    atomic_store_explicit(&v->buffer_wait_callbacks, 0, memory_order_relaxed);
    if (atomic_exchange_explicit(&v->playing, false, memory_order_acq_rel)) {
        if (v->on_drained != NULL) {
            v->on_drained(v->ctx);
        }
    }
}

bool deskdive_vpio_is_playing(const DeskDiveVpio *v) {
    if (v == NULL) {
        return false;
    }
    return atomic_load_explicit(&v->playing, memory_order_acquire);
}

void deskdive_vpio_stop(DeskDiveVpio *v) {
    if (v == NULL) {
        return;
    }
    AudioOutputUnitStop(v->unit);
    AudioUnitUninitialize(v->unit);
    AudioComponentInstanceDispose(v->unit);
    free(v);
}
