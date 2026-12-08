# Detailed Supplementary Experimental Results for DPG-MoE

## Mean routing weight results under different losses (%)

<table>
<thead>
<tr><th align="center" rowspan="2">Test condition</th><th align="center" colspan="3">w/o L<sub>domain</sub></th><th align="center" colspan="3">w/ L<sub>domain</sub></th></tr>
<tr><th align="center">ASV19 expert</th><th align="center">CFAD expert</th><th align="center">Codecfake expert</th><th align="center">ASV19 expert</th><th align="center">CFAD expert</th><th align="center">Codecfake expert</th></tr>
</thead>
<tbody>
<tr><td align="center">19LA</td><td align="center">3.34</td><td align="center">10.04</td><td align="center">86.62</td><td align="center">31.81</td><td align="center">26.42</td><td align="center">41.77</td></tr>
<tr><td align="center">CFAD Seen</td><td align="center">0.66</td><td align="center">33.18</td><td align="center">66.16</td><td align="center">27.54</td><td align="center">38.47</td><td align="center">33.99</td></tr>
<tr><td align="center">CFAD Unseen</td><td align="center">0.91</td><td align="center">41.43</td><td align="center">57.66</td><td align="center">26.25</td><td align="center">40.07</td><td align="center">33.68</td></tr>
<tr><td align="center">Codecfake Seen</td><td align="center">3.17</td><td align="center">47.02</td><td align="center">49.81</td><td align="center">25.75</td><td align="center">37.44</td><td align="center">36.81</td></tr>
<tr><td align="center">Codecfake Unseen</td><td align="center">3.12</td><td align="center">58.74</td><td align="center">38.14</td><td align="center">20.71</td><td align="center">40.66</td><td align="center">38.63</td></tr>
<tr><td align="center">21LA</td><td align="center">2.46</td><td align="center">8.89</td><td align="center">88.66</td><td align="center">30.49</td><td align="center">24.75</td><td align="center">44.76</td></tr>
<tr><td align="center">21DF</td><td align="center">0.99</td><td align="center">2.67</td><td align="center">96.34</td><td align="center">31.79</td><td align="center">25.89</td><td align="center">42.32</td></tr>
<tr><td align="center">ADD2022</td><td align="center">0.66</td><td align="center">21.96</td><td align="center">77.38</td><td align="center">29.49</td><td align="center">36.80</td><td align="center">33.70</td></tr>
<tr><td align="center">CD-ADD</td><td align="center">3.67</td><td align="center">4.55</td><td align="center">91.78</td><td align="center">31.33</td><td align="center">24.49</td><td align="center">44.18</td></tr>
<tr><td align="center">ITW</td><td align="center">3.18</td><td align="center">23.66</td><td align="center">73.16</td><td align="center">29.77</td><td align="center">29.60</td><td align="center">40.63</td></tr>
<tr><td align="center">SONAR</td><td align="center">12.64</td><td align="center">35.03</td><td align="center">52.33</td><td align="center">30.48</td><td align="center">32.07</td><td align="center">37.46</td></tr>
</tbody>
</table>

## EER results of DPG-MoE using CFM and K-means prototypes (%)

<table>
<thead>
<tr><th align="center" rowspan="2">Systems</th><th align="center" rowspan="2">19LA</th><th align="center" colspan="2">CFAD</th><th align="center" colspan="2">Codecfake</th><th align="center" rowspan="2">21LA</th><th align="center" rowspan="2">21DF</th><th align="center" rowspan="2">ADD2022</th><th align="center" rowspan="2">CD-ADD</th><th align="center" rowspan="2">ITW</th><th align="center" rowspan="2">SONAR</th><th align="center" rowspan="2">Mean</th></tr>
<tr><th align="center">Seen</th><th align="center">Unseen</th><th align="center">Seen</th><th align="center">Unseen</th></tr>
</thead>
<tbody>
<tr><td align="center">DPG-MoE (K-means)</td><td align="center">1.89</td><td align="center"><strong>1.99</strong></td><td align="center">24.47</td><td align="center">0.69</td><td align="center">34.27</td><td align="center">14.17</td><td align="center">7.47</td><td align="center"><strong>9.55</strong></td><td align="center">14.30</td><td align="center">10.54</td><td align="center"><strong>19.17</strong></td><td align="center">12.59</td></tr>
<tr><td align="center">DPG-MoE (CFM)</td><td align="center"><strong>1.59</strong></td><td align="center"><strong>1.99</strong></td><td align="center"><strong>24.34</strong></td><td align="center"><strong>0.64</strong></td><td align="center"><strong>31.23</strong></td><td align="center"><strong>14.04</strong></td><td align="center"><strong>6.06</strong></td><td align="center">9.86</td><td align="center"><strong>12.05</strong></td><td align="center"><strong>9.89</strong></td><td align="center">19.30</td><td align="center"><strong>11.91</strong></td></tr>
</tbody>
</table>

## Sensitivity to the routing alignment loss weight λ (EER %)

<table>
<thead>
<tr><th align="center" rowspan="2">λ</th><th align="center" rowspan="2">19LA</th><th align="center" colspan="2">CFAD</th><th align="center" colspan="2">Codecfake</th><th align="center" rowspan="2">21LA</th><th align="center" rowspan="2">21DF</th><th align="center" rowspan="2">ADD2022</th><th align="center" rowspan="2">CD-ADD</th><th align="center" rowspan="2">ITW</th><th align="center" rowspan="2">SONAR</th><th align="center" rowspan="2">Mean</th></tr>
<tr><th align="center">Seen</th><th align="center">Unseen</th><th align="center">Seen</th><th align="center">Unseen</th></tr>
</thead>
<tbody>
<tr><td align="center">0</td><td align="center">1.86</td><td align="center">2.60</td><td align="center">24.64</td><td align="center">0.76</td><td align="center"><strong>18.94</strong></td><td align="center">18.46</td><td align="center">12.64</td><td align="center">10.16</td><td align="center">33.53</td><td align="center">21.76</td><td align="center">20.01</td><td align="center">15.03</td></tr>
<tr><td align="center">0.1</td><td align="center"><strong>1.59</strong></td><td align="center"><strong>1.99</strong></td><td align="center"><strong>24.34</strong></td><td align="center"><strong>0.64</strong></td><td align="center">31.23</td><td align="center"><strong>14.04</strong></td><td align="center"><strong>6.06</strong></td><td align="center"><strong>9.86</strong></td><td align="center">12.05</td><td align="center"><strong>9.89</strong></td><td align="center"><strong>19.30</strong></td><td align="center"><strong>11.91</strong></td></tr>
<tr><td align="center">0.5</td><td align="center">1.58</td><td align="center">2.29</td><td align="center">24.36</td><td align="center">0.59</td><td align="center">34.84</td><td align="center">15.14</td><td align="center">6.24</td><td align="center">10.13</td><td align="center"><strong>11.00</strong></td><td align="center">10.38</td><td align="center">21.38</td><td align="center">12.54</td></tr>
</tbody>
</table>

## Sensitivity to the routing alignment temperature τ (EER %)

<table>
<thead>
<tr><th align="center" rowspan="2">τ</th><th align="center" rowspan="2">19LA</th><th align="center" colspan="2">CFAD</th><th align="center" colspan="2">Codecfake</th><th align="center" rowspan="2">21LA</th><th align="center" rowspan="2">21DF</th><th align="center" rowspan="2">ADD2022</th><th align="center" rowspan="2">CD-ADD</th><th align="center" rowspan="2">ITW</th><th align="center" rowspan="2">SONAR</th><th align="center" rowspan="2">Mean</th></tr>
<tr><th align="center">Seen</th><th align="center">Unseen</th><th align="center">Seen</th><th align="center">Unseen</th></tr>
</thead>
<tbody>
<tr><td align="center">0.05</td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td></tr>
<tr><td align="center">0.15</td><td align="center">1.59</td><td align="center">1.99</td><td align="center">24.34</td><td align="center">0.64</td><td align="center">31.23</td><td align="center">14.04</td><td align="center">6.06</td><td align="center">9.86</td><td align="center">12.05</td><td align="center">9.89</td><td align="center">19.30</td><td align="center">11.91</td></tr>
<tr><td align="center">0.30</td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center"></td></tr>
</tbody>
</table>

## Sensitivity to the fusion coefficient α (EER %)

<table>
<thead>
<tr><th align="center" rowspan="2">α</th><th align="center" rowspan="2">19LA</th><th align="center" colspan="2">CFAD</th><th align="center" colspan="2">Codecfake</th><th align="center" rowspan="2">21LA</th><th align="center" rowspan="2">21DF</th><th align="center" rowspan="2">ADD2022</th><th align="center" rowspan="2">CD-ADD</th><th align="center" rowspan="2">ITW</th><th align="center" rowspan="2">SONAR</th><th align="center" rowspan="2">Mean</th></tr>
<tr><th align="center">Seen</th><th align="center">Unseen</th><th align="center">Seen</th><th align="center">Unseen</th></tr>
</thead>
<tbody>
<tr><td align="center">0.00</td><td align="center">0.75</td><td align="center"><strong>0.65</strong></td><td align="center">24.27</td><td align="center">0.15</td><td align="center">16.80</td><td align="center">18.05</td><td align="center">25.06</td><td align="center">11.77</td><td align="center">31.86</td><td align="center">22.62</td><td align="center">21.28</td><td align="center">15.75</td></tr>
<tr><td align="center">0.01</td><td align="center">0.75</td><td align="center">0.69</td><td align="center">24.29</td><td align="center">0.14</td><td align="center"><strong>16.09</strong></td><td align="center">13.16</td><td align="center">8.18</td><td align="center"><strong>9.07</strong></td><td align="center">11.26</td><td align="center">9.30</td><td align="center">21.20</td><td align="center">10.38</td></tr>
<tr><td align="center">0.02</td><td align="center">0.73</td><td align="center">0.71</td><td align="center">24.31</td><td align="center"><strong>0.13</strong></td><td align="center">16.16</td><td align="center">12.88</td><td align="center">6.81</td><td align="center">9.10</td><td align="center">10.39</td><td align="center"><strong>9.20</strong></td><td align="center">20.79</td><td align="center"><strong>10.11</strong></td></tr>
<tr><td align="center">0.03</td><td align="center">0.72</td><td align="center">0.74</td><td align="center">24.31</td><td align="center"><strong>0.13</strong></td><td align="center">16.55</td><td align="center"><strong>12.84</strong></td><td align="center">6.47</td><td align="center">9.14</td><td align="center">10.36</td><td align="center">9.26</td><td align="center">20.85</td><td align="center">10.12</td></tr>
<tr><td align="center">0.04</td><td align="center">0.71</td><td align="center">0.78</td><td align="center">24.33</td><td align="center"><strong>0.13</strong></td><td align="center">17.18</td><td align="center">12.91</td><td align="center">6.31</td><td align="center">9.20</td><td align="center"><strong>10.32</strong></td><td align="center">9.30</td><td align="center">20.85</td><td align="center">10.18</td></tr>
<tr><td align="center">0.05</td><td align="center">0.71</td><td align="center">0.81</td><td align="center">24.37</td><td align="center">0.14</td><td align="center">17.86</td><td align="center">12.96</td><td align="center">6.23</td><td align="center">9.20</td><td align="center">10.35</td><td align="center">9.28</td><td align="center">20.62</td><td align="center">10.23</td></tr>
<tr><td align="center">0.08</td><td align="center">0.68</td><td align="center">0.87</td><td align="center">24.36</td><td align="center">0.14</td><td align="center">19.81</td><td align="center">13.07</td><td align="center">6.10</td><td align="center">9.22</td><td align="center">10.50</td><td align="center">9.32</td><td align="center">20.54</td><td align="center">10.42</td></tr>
<tr><td align="center">0.10</td><td align="center">0.67</td><td align="center">0.89</td><td align="center">24.36</td><td align="center">0.14</td><td align="center">20.88</td><td align="center">13.12</td><td align="center">6.05</td><td align="center">9.25</td><td align="center">10.57</td><td align="center">9.36</td><td align="center">20.44</td><td align="center">10.52</td></tr>
<tr><td align="center">0.20</td><td align="center">0.63</td><td align="center">0.93</td><td align="center">24.29</td><td align="center">0.15</td><td align="center">23.77</td><td align="center">13.32</td><td align="center"><strong>6.00</strong></td><td align="center">9.30</td><td align="center">10.79</td><td align="center">9.39</td><td align="center">20.01</td><td align="center">10.78</td></tr>
<tr><td align="center">0.50</td><td align="center"><strong>0.59</strong></td><td align="center">1.08</td><td align="center"><strong>24.13</strong></td><td align="center">0.18</td><td align="center">26.32</td><td align="center">13.49</td><td align="center">6.01</td><td align="center">9.40</td><td align="center">11.08</td><td align="center">9.48</td><td align="center"><strong>19.48</strong></td><td align="center">11.02</td></tr>
</tbody>
</table>

## Performance comparison of fused systems (EER %)

<table>
<thead>
<tr><th align="center" rowspan="2">Systems</th><th align="center" rowspan="2">19LA</th><th align="center" colspan="2">CFAD</th><th align="center" colspan="2">Codecfake</th><th align="center" rowspan="2">21LA</th><th align="center" rowspan="2">21DF</th><th align="center" rowspan="2">ADD2022</th><th align="center" rowspan="2">CD-ADD</th><th align="center" rowspan="2">ITW</th><th align="center" rowspan="2">SONAR</th><th align="center" rowspan="2">Mean</th></tr>
<tr><th align="center">Seen</th><th align="center">Unseen</th><th align="center">Seen</th><th align="center">Unseen</th></tr>
</thead>
<tbody>
<tr><td align="center">Feature-Concat MoE-C [16]</td><td align="center">0.75</td><td align="center">0.96</td><td align="center">24.28</td><td align="center">0.14</td><td align="center">16.77</td><td align="center"><strong>12.64</strong></td><td align="center">7.07</td><td align="center">9.61</td><td align="center">11.07</td><td align="center">11.55</td><td align="center">21.63</td><td align="center">10.59</td></tr>
<tr><td align="center">Transformer-Gated MoE-C [18]</td><td align="center">0.75</td><td align="center">0.89</td><td align="center"><strong>24.27</strong></td><td align="center">0.14</td><td align="center">16.28</td><td align="center">13.11</td><td align="center">7.51</td><td align="center">9.60</td><td align="center">11.18</td><td align="center">11.85</td><td align="center">21.50</td><td align="center">10.64</td></tr>
<tr><td align="center">Ensemble-C [19]</td><td align="center">0.74</td><td align="center"><strong>0.59</strong></td><td align="center">24.28</td><td align="center">0.14</td><td align="center">16.26</td><td align="center">13.81</td><td align="center">11.33</td><td align="center">9.48</td><td align="center">13.07</td><td align="center">11.12</td><td align="center">21.33</td><td align="center">11.11</td></tr>
<tr><td align="center">DPG-MoE-C</td><td align="center"><strong>0.73</strong></td><td align="center">0.71</td><td align="center">24.31</td><td align="center"><strong>0.13</strong></td><td align="center"><strong>16.16</strong></td><td align="center">12.88</td><td align="center"><strong>6.81</strong></td><td align="center"><strong>9.10</strong></td><td align="center"><strong>10.39</strong></td><td align="center"><strong>9.20</strong></td><td align="center"><strong>20.79</strong></td><td align="center"><strong>10.11</strong></td></tr>
</tbody>
</table>
