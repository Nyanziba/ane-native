// Average power per component (CPU, GPU, ANE, DRAM, ...) over a time window, without root.
// Reads the "Energy Model" channels of the private IOReport library, as macmon does.
// usage: ane_power <seconds>
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup,
                                                   uint64_t a, uint64_t b, uint64_t c);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *allocator,
                                                          CFMutableDictionaryRef channels,
                                                          CFMutableDictionaryRef *subscribed,
                                                          uint64_t channel_id, CFTypeRef options);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef subscription,
                                             CFMutableDictionaryRef subscribed, CFTypeRef options);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef before, CFDictionaryRef after,
                                                  CFTypeRef options);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef channel);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef channel);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef channel, int32_t index);

static double joules_per_unit(CFStringRef unit) {
    if (unit == NULL) return 0;
    if (CFStringCompare(unit, CFSTR("mJ"), 0) == kCFCompareEqualTo) return 1e-3;
    if (CFStringCompare(unit, CFSTR("uJ"), 0) == kCFCompareEqualTo) return 1e-6;
    if (CFStringCompare(unit, CFSTR("nJ"), 0) == kCFCompareEqualTo) return 1e-9;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2 || atof(argv[1]) <= 0) {
        fprintf(stderr, "usage: %s <seconds>\n", argv[0]);
        return 2;
    }
    const double seconds = atof(argv[1]);
    CFDictionaryRef channels = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
    if (channels == NULL) {
        fprintf(stderr, "no Energy Model channels\n");
        return 1;
    }
    CFMutableDictionaryRef mutable_channels =
        CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, channels);
    CFMutableDictionaryRef subscribed = NULL;
    IOReportSubscriptionRef subscription =
        IOReportCreateSubscription(NULL, mutable_channels, &subscribed, 0, NULL);
    if (subscription == NULL) {
        fprintf(stderr, "IOReport subscription failed\n");
        return 1;
    }
    CFDictionaryRef before = IOReportCreateSamples(subscription, subscribed, NULL);
    usleep((useconds_t)(seconds * 1e6));
    CFDictionaryRef after = IOReportCreateSamples(subscription, subscribed, NULL);
    CFDictionaryRef delta = IOReportCreateSamplesDelta(before, after, NULL);
    CFArrayRef samples = CFDictionaryGetValue(delta, CFSTR("IOReportChannels"));
    for (CFIndex index = 0; index < CFArrayGetCount(samples); ++index) {
        CFDictionaryRef channel = CFArrayGetValueAtIndex(samples, index);
        const double scale = joules_per_unit(IOReportChannelGetUnitLabel(channel));
        const double watts = IOReportSimpleGetIntegerValue(channel, 0) * scale / seconds;
        if (watts <= 0) continue;
        char name[128];
        CFStringGetCString(IOReportChannelGetChannelName(channel), name, sizeof name,
                           kCFStringEncodingUTF8);
        printf("%-24s %8.3f W\n", name, watts);
    }
    return 0;
}
